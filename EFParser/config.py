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
merge_threshold = 0.75
demonstration_threshold = 0.65
demonstration_stop_threshold = 0.5
example_num = 3
use_parsing_cache_correcting = True
use_format_check = True
use_overspecific_check = True
use_overgeneral_check = True
max_search_times = 2000
