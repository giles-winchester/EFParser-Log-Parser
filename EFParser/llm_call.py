"""One policy for every LLM call (template query, over-specific correction, template merge).

- One retry layer: ours. The OpenAI client's own retries are off; with them (2 retries, 600 s
  timeout each) inside our loop of 3, one answer that never ended cost 9 attempts of 10 minutes.
- Every attempt has an output cap (max_tokens) and a timeout, so a runaway answer fails fast.
- Attempts follow config.llm_attempts: greedy first, so the same input mostly gives the same template;
  then one sampled retry with some reasoning, because repeating a greedy request repeats its answer.
- An attempt fails on an error or timeout, an empty answer, or an answer cut off at max_tokens.
- complete() returns "" when every attempt fails. Each caller then falls back (see its comments),
  and the failure is counted in `stats` and written to the failure log, if one is set.
"""
import json
from collections import Counter

from openai import OpenAI

from EFParser import config

# Per step: "calls", "retried", "recovered by retry", "failed", and one count per failure reason.
stats = Counter()
_failure_log = None


def make_client(base_url, api_key):
    return OpenAI(api_key=api_key, base_url=base_url, max_retries=0, timeout=config.request_timeout)


def set_failure_log(path):
    """ Append one JSON line per failed call to `path`; None stops logging. """
    global _failure_log
    if _failure_log is not None:
        _failure_log.close()
    _failure_log = open(path, "a", encoding="utf-8") if path else None


def stats_summary():
    return {k: stats[k] for k in sorted(stats)}


def complete(client, step, messages, context=None):
    """ Return (answer text, total tokens) from the first attempt that succeeds, or ("", 0).

    `step` names the caller in stats and in the failure log; `context` (e.g. the log line)
    is written to the failure log alongside the prompt.
    """
    stats[f"{step}: calls"] += 1
    reasons = []
    for n, options in enumerate(config.llm_attempts):
        if n == 1:
            stats[f"{step}: retried"] += 1
        try:
            answer = client.chat.completions.create(model=config.model, messages=messages, **options)
            choice = answer.choices[0]
            text = choice.message.content or ""
            if choice.finish_reason == "length":
                reason = f"cut off at max_tokens={options.get('max_tokens')}"
            elif not text.strip():
                reason = "empty answer"
            else:
                if n > 0:
                    stats[f"{step}: recovered by retry"] += 1
                usage = getattr(answer, "usage", None)
                return text, (usage.total_tokens if usage else 0)
        except Exception as e:  # timeout, connection or server error
            reason = f"{type(e).__name__}: {e}"[:300]
        reasons.append(reason)
        stats[f"{step}: attempt failed, {reason.split(':')[0]}"] += 1
        print(f"LLM {step} attempt {n + 1} failed: {reason}")

    stats[f"{step}: failed"] += 1
    if _failure_log is not None:
        _failure_log.write(json.dumps({"step": step, "reasons": reasons, "context": context,
                                       "prompt": messages[-1]["content"]}) + "\n")
        _failure_log.flush()
    return "", 0
