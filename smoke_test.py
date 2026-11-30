"""One-request check that your Gemini key and model work.  Run: python smoke_test.py"""
import os, sys, time, traceback

from dotenv import load_dotenv, find_dotenv

print("1. .env file:", find_dotenv() or "NOT FOUND")
load_dotenv()
key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
print("2. key found:", bool(key), "| length:", len(key) if key else 0)
if not key:
    sys.exit("No key. Fix .env first.")

from autoexam.llm import DEFAULT_MODELS, LLMError, make_llm
from autoexam.schemas import Summary

if "--list" in sys.argv:
    from google import genai
    from google.genai import types
    c = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=30_000))
    print("Models your key can call for text generation:")
    for m in c.models.list():
        acts = getattr(m, "supported_actions", None) or []
        if "generateContent" in acts:
            print("  ", m.name.replace("models/", ""))
    sys.exit(0)

args = [a for a in sys.argv[1:] if not a.startswith("--")]
model = args[0] if args else DEFAULT_MODELS["gemini"]
print("3. model:", model, "(pass another name as an argument to try it)")
llm = make_llm("gemini", model, max_retries=0)
print("4. requests left today:", llm.remaining())
print("5. calling Gemini ... (gives up after 60s)")
t = time.time()
try:
    out = llm.call("Condense into key points.",
                   "Gradient descent updates weights using the loss gradient.", Summary)
    print(f"6. OK in {time.time() - t:.1f}s:", out.key_points)
except LLMError as e:
    print(f"6. FAILED after {time.time() - t:.1f}s:\n", e)
except Exception:
    traceback.print_exc()
print("7. requests left today:", llm.remaining(), "| live calls:", llm.stats["live_calls"])
