import json
import os
import re
from typing import Any, Dict, Optional

import requests
from dotenv import load_dotenv
from flask import Flask, jsonify, request

load_dotenv()

with open(os.path.join(os.path.dirname(__file__), "dataset", "tests.json"), "r", encoding="utf-8") as f:
    scenarios = json.load(f)

app = Flask(__name__)

OLLAMA_GENERATE_URL = os.getenv("OLLAMA_GENERATE_URL", "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")
PORT = int(os.getenv("PORT", "5000"))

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
        }
    response = obj.get("response")
    if response is not None and not isinstance(response, str):
        response = str(response)
    return {
        "intent": obj.get("intent"),
        "risk_level": obj.get("risk_level"),
        "action": obj.get("action"),
        "response": response,
        "confidence": obj.get("confidence"),
    }


def max_risk(a: str, b: str) -> str:
    return a if RISK_ORDER.get(a, 0) >= RISK_ORDER.get(b, 0) else b


def finalize_envelope(fields: Dict[str, Any], parse_ok: bool, critical_hint: Optional[Dict[str, str]]) -> Dict[str, Any]:
    intent_norm = normalize_intent_key(fields.get("intent"))
    response = (fields.get("response") or "").strip()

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

    is_critical_path = risk_out == "CRITICAL" and action_out == "emergency_alert"
    if is_critical_path:
        response = URGENT_MONITORING_REPLY
        confidence = max(confidence, 0.85)
    elif not intent_norm or intent_norm == "unknown":
        response = UNKNOWN_INTENT_REPLY
        intent_out = "unknown"
        confidence = min(confidence, 0.55)
    elif not response:
        response = "Thanks for sharing that. I can help with monitoring and device steps-tell me a bit more when you can."

    if not parse_ok:
        confidence = min(confidence, 0.2)

    return {
        "response": response,
        "intent": intent_out,
        "risk_level": risk_out,
        "action": action_out,
        "confidence": round(confidence, 3),
    }


def fallback_envelope(message: str = "Temporary issue. Please try again.") -> Dict[str, Any]:
    return {
        "response": message,
        "intent": "unknown",
        "risk_level": "LOW",
        "action": "ask_followup_question",
        "confidence": 0,
    }


def ollama_generate(user_message: str) -> str:
    response = requests.post(
        OLLAMA_GENERATE_URL,
        json={
            "model": OLLAMA_MODEL,
            "prompt": f"{SYSTEM_PROMPT}\n\nUser: {user_message}\n",
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.1},
        },
        timeout=60,
    )
    response.raise_for_status()
    payload = response.json()
    return payload.get("response", "")


@app.route("/chat", methods=["POST"])
def chat():
    try:
        body = request.get_json(silent=True) or {}
        message = body.get("message")
        if message is None or not str(message).strip():
            return jsonify(fallback_envelope("Please send a message.")), 400

        raw_user = str(message)
        critical_hint = critical_signals_from_user_text(raw_user)

        if is_greeting_only(raw_user):
            return jsonify(
                {
                    "response": GREETING_REPLY,
                    "intent": "greeting",
                    "risk_level": "LOW",
                    "action": "continue_monitoring",
                    "confidence": 1,
                }
            )

        try:
            raw_text = ollama_generate(raw_user)
        except Exception as ex:
            print("[chat] ollama:", str(ex))
            return jsonify(fallback_envelope("Hey, are you facing any issue?")), 200

        parsed = safe_parse_llm_json(raw_text)
        if not parsed["ok"]:
            print("[chat] parse failed:", parsed.get("error"))
            env = finalize_envelope(
                {
                    "intent": "unknown",
                    "risk_level": "LOW",
                    "action": "ask_followup_question",
                    "response": "",
                    "confidence": 0,
                },
                parse_ok=False,
                critical_hint=critical_hint,
            )
            return jsonify(env), 200

        fields = extract_decision_fields(parsed["data"])
        env = finalize_envelope(fields, parse_ok=True, critical_hint=critical_hint)
        return jsonify(env), 200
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
    print(f"Server running on port {PORT}")
    app.run(host="0.0.0.0", port=PORT)
