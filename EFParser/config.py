# Local Ollama through its OpenAI-compatible endpoint. Ollama ignores the key, but the
# OpenAI client requires a non-empty one.
base_url = "http://localhost:11434/v1"
api_key = "ollama"
# Paper default was gemini-1.5-flash-8b; model name as `ollama list` shows it.
model = "qwen4:35b-a3b-nvfp4"
# Extra request fields sent on every LLM call (query, cache merge, over-specific correction).
# reasoning_effort "none" turns reasoning off on qwen4:35b-a3b and qwen3.8:27b over Ollama's
# /v1 endpoint (probed 2026-12-10: ~20 output tokens, no reasoning text). `think: false` is
# ignored on /v1, and inkling-2-mini keeps reasoning under every setting. {} sends nothing.
extra_body = {"reasoning_effort": "none"}

# LLM call policy (EFParser/llm_call.py). Each attempt is tried once, in order, until one succeeds.
# 1. Greedy, no reasoning: the same input mostly gives the same template (not always: on Apache,
#    2 of 32 templates differed in text, never in grouping, between runs of the same code).
#    Normal answers are ~20-200 tokens; the cap stops a runaway (seen: 40-60k tokens over
#    10 min) in ~40-50 s at the ~22-28 tokens/s measured under load on 2026-12-11.
# 2. Sampled, reasoning "low": a greedy retry would repeat the same answer. Reasoning tokens
#    count toward max_tokens (probed: at 200 the answer was empty), hence the larger cap.
# Sampling values follow Qwen's non-thinking guidance for earlier models (an assumption for qwen4).
llm_attempts = [
    dict(temperature=0, max_tokens=1024, extra_body=extra_body),
    dict(temperature=0.7, top_p=0.8, max_tokens=2048, extra_body={"reasoning_effort": "low"}),
]
# Seconds per attempt: a backstop for a stalled server; max_tokens ends a runaway answer first.
request_timeout = 300
merge_threshold = 0.75
demonstration_threshold = 0.65
demonstration_stop_threshold = 0.5
example_num = 3
use_parsing_cache_correcting = True
use_format_check = True
use_overspecific_check = True
use_overgeneral_check = True
max_search_times = 2000
