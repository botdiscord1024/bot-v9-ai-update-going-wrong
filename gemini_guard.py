import asyncio
import time
import os
from datetime import date

from google import genai
from google.genai import types

_client = genai.Client(
    api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
)

MAX_CALLS_PER_DAY = 200
MAX_CALLS_PER_30S = 10

# Safety settings — block medium and above for all harm categories
DEFAULT_SAFETY = [
    types.SafetySetting(
        category="HARM_CATEGORY_HARASSMENT",
        threshold="BLOCK_MEDIUM_AND_ABOVE",
    ),
    types.SafetySetting(
        category="HARM_CATEGORY_HATE_SPEECH",
        threshold="BLOCK_MEDIUM_AND_ABOVE",
    ),
    types.SafetySetting(
        category="HARM_CATEGORY_SEXUALLY_EXPLICIT",
        threshold="BLOCK_MEDIUM_AND_ABOVE",
    ),
    types.SafetySetting(
        category="HARM_CATEGORY_DANGEROUS_CONTENT",
        threshold="BLOCK_MEDIUM_AND_ABOVE",
    ),
]

# ── Internal State ─────────────────────────────────────────────────────────
_calls_today     = 0
_today_date      = date.today()
_request_history = []
_lock            = asyncio.Lock()


def _reset_daily_if_needed():
    global _calls_today, _today_date
    today = date.today()
    if today != _today_date:
        _calls_today = 0
        _today_date  = today


async def ask_gemini(
    contents,
    system=None,
    model_name="gemini-2.5-flash",
    history=None,
    safety_settings=None,
):
    """
    Send a message to Gemini using the new google.genai SDK.

    Parameters
    ----------
    contents : list
        New message parts — strings and/or PIL.Image objects.
    system : str | None
        System instruction text.
    model_name : str
        Gemini model variant (default: gemini-2.5-flash).
    history : list[dict] | None
        Reply-chain history:
        [{"role": "user"|"model", "parts": [{"text": "..."}]}, ...]
    safety_settings : list | None
        Override safety settings. Defaults to BLOCK_MEDIUM_AND_ABOVE.
    """
    global _calls_today, _request_history

    async with _lock:
        _reset_daily_if_needed()

        if _calls_today >= MAX_CALLS_PER_DAY:
            print("❌ Gemini Guard: Daily limit reached!")
            return "⚠️ The daily limit for AI requests has been reached. Please try again tomorrow."

        now = time.time()
        _request_history = [t for t in _request_history if now - t < 30]
        if len(_request_history) >= MAX_CALLS_PER_30S:
            print(f"⚠️ Gemini Guard: Rate-limiting ({len(_request_history)} in 30s)")
            return "⏱️ The system is currently busy. Please try again in a few seconds!"

        _request_history.append(now)
        _calls_today += 1

    try:
        cfg = types.GenerateContentConfig(
            system_instruction=system or "",
            safety_settings=safety_settings or DEFAULT_SAFETY,
            max_output_tokens=1024,
        )

        # Build the full message list: history + new message
        all_messages = []

        if history:
            for turn in history:
                role  = turn.get("role", "user")
                parts = turn.get("parts", [])
                text  = parts[0].get("text", "") if parts and isinstance(parts[0], dict) else ""
                if text:
                    all_messages.append(
                        types.Content(role=role, parts=[types.Part(text=text)])
                    )

        # Build the new user turn from contents
        new_parts = []
        for item in contents:
            if isinstance(item, str):
                new_parts.append(types.Part(text=item))
            else:
                # PIL Image — convert to inline bytes
                import io
                buf = io.BytesIO()
                item.save(buf, format="PNG")
                new_parts.append(
                    types.Part(
                        inline_data=types.Blob(
                            mime_type="image/png",
                            data=buf.getvalue(),
                        )
                    )
                )

        if new_parts:
            all_messages.append(types.Content(role="user", parts=new_parts))

        response = await asyncio.to_thread(
            _client.models.generate_content,
            model=model_name,
            contents=all_messages,
            config=cfg,
        )

        return response.text.strip()

    except Exception as e:
        print(f"❌ Gemini Guard Core Error: {e}")
        raise e


def get_stats() -> dict:
    _reset_daily_if_needed()
    now = time.time()
    active_30s = len([t for t in _request_history if now - t < 30])
    return {
        "calls_today":    _calls_today,
        "calls_this_30s": active_30s,
        "daily_limit":    MAX_CALLS_PER_DAY,
    }
