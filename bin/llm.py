"""Tiny OpenAI-compatible client for llama-swap (llama.cpp), with strict-JSON helpers and a mock mode.

Every judgment call in the pipeline goes through chat_json(): it asks the model for JSON,
strips <think> blocks / code fences, parses, validates with a caller-supplied function and
retries with the validation error fed back to the model.

Talks to llama-swap at cfg["base_url"] (http://127.0.0.1:8080/v1) with model
qwen4-35b-a3b. llama-swap loads the model on demand; the first request
may take tens of seconds. Keep prompts within 65K context (see max_prompt_tokens).
Vision calls use OpenAI-style image_url parts, which llama.cpp accepts when the
model has an mmproj (Qwen4 35B A3B does).
"""
import base64, json, re, time

try:
    import requests
except ImportError:  # requests is installed by setup.sh; keep import errors readable
    requests = None


class LLMError(RuntimeError):
    pass


class _TruncatedReplyError(ValueError):
    pass


def _step_down_reasoning(eff):
    return {"high": "medium", "medium": "low", "low": "none"}.get(eff, "none")


def est_tokens(text):
    """Rough token estimate (~3.6 chars/token for English transcript text)."""
    return int(len(text) / 3.6) + 1


def image_part(path):
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    mime = "image/png" if path.lower().endswith(".png") else "image/jpeg"
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}


def extract_json(text):
    """Pull the first JSON object/array out of a model reply."""
    if text is None:
        raise ValueError("empty reply")
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I)
    t = re.sub(r"^.*?</think>", "", t, flags=re.S | re.I)  # unclosed opening tag case
    m = re.search(r"```(?:json)?\s*(.*?)```", t, flags=re.S)
    if m:
        t = m.group(1)
    t = t.strip()
    start = min([i for i in (t.find("{"), t.find("[")) if i >= 0], default=-1)
    if start < 0:
        raise ValueError("no JSON object found in reply")
    opener = t[start]; closer = "}" if opener == "{" else "]"
    depth = 0; in_str = False; esc = False
    for i in range(start, len(t)):
        c = t[i]
        if in_str:
            if esc: esc = False
            elif c == "\\": esc = True
            elif c == '"': in_str = False
            continue
        if c == '"': in_str = True
        elif c == opener: depth += 1
        elif c == closer:
            depth -= 1
            if depth == 0:
                return json.loads(t[start:i + 1])
    raise ValueError("unbalanced JSON in reply")


def _headers(cfg):
    return {"Authorization": f"Bearer {cfg.get('api_key', 'no-key')}"}


class LLM:
    def __init__(self, cfg, mock=False, log=print):
        self.cfg = cfg
        self.mock = mock
        self.log = log
        self._mock_seen = set()
        self._reasoning_rejected = False
        self.calls = 0

    # ---- raw call -------------------------------------------------------
    def _post(self, messages, schema=None, max_tokens=None, reasoning_effort=None, temperature=None):
        if requests is None:
            raise LLMError("python 'requests' not installed")
        c = self.cfg
        body = {"model": c["model"], "messages": messages,
                "temperature": c.get("temperature", 0.4) if temperature is None else float(temperature),
                "max_tokens": max_tokens or c.get("max_tokens", 6000), "stream": False}
        eff = reasoning_effort if reasoning_effort is not None else c.get("reasoning_effort")
        if eff and not self._reasoning_rejected:
            body["reasoning_effort"] = eff  # e.g. "none" for bulk scan, "medium" for final judgment
        if schema and c.get("structured_output", True):
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "reply", "strict": True, "schema": schema}}
        url = c["base_url"].rstrip("/") + "/chat/completions"
        headers = _headers(c)
        # First request may wait while llama-swap loads the model (tens of seconds).
        r = requests.post(url, json=body, headers=headers, timeout=c.get("timeout_s", 900))
        if r.status_code == 400:
            retry = False
            if "response_format" in body:
                # llama.cpp / older servers may reject json_schema: retry unstructured
                self.log("  structured output rejected by server, retrying without schema (and for the rest of this run)")
                body.pop("response_format"); self.cfg["structured_output"] = False
                retry = True
            if "reasoning_effort" in body and ("reasoning_effort" in (r.text or "") or not retry):
                body.pop("reasoning_effort", None)
                self.cfg["reasoning_effort"] = None
                self._reasoning_rejected = True
                retry = True
            if retry:
                r = requests.post(url, json=body, headers=headers, timeout=c.get("timeout_s", 900))
        if r.status_code != 200:
            raise LLMError(f"llama-swap HTTP {r.status_code}: {r.text[:500]}")
        choice = r.json()["choices"][0]
        msg = choice["message"]
        finish_reason = choice.get("finish_reason")
        content = msg.get("content") or ""
        if not content.strip():
            if finish_reason == "length":
                raise _TruncatedReplyError("reply truncated at max_tokens before JSON output")
            if msg.get("reasoning_content"):
                content = msg["reasoning_content"]  # model put everything in its reasoning channel
        return content

    # ---- JSON call with validation + retries ----------------------------
    def chat_json(self, task, system, user_parts, validate, schema=None, mock_fn=None, max_tokens=None, reasoning_effort=None, temperature=None):
        """user_parts: str or list of OpenAI content parts. validate(obj) -> cleaned obj or raises ValueError."""
        content = user_parts if isinstance(user_parts, list) else [{"type": "text", "text": user_parts}]
        messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
        retries = self.cfg.get("retries", 3)
        cur_eff = reasoning_effort if reasoning_effort is not None else self.cfg.get("reasoning_effort")
        last_err = None
        for attempt in range(1, retries + 1):
            self.calls += 1
            t0 = time.time()
            try:
                if self.mock:
                    reply = self._mock_reply(task, mock_fn)
                else:
                    reply = self._post(messages, schema=schema, max_tokens=max_tokens, reasoning_effort=cur_eff, temperature=temperature)
            except _TruncatedReplyError as e:
                last_err = str(e)
                self.log(f"  [{task}] attempt {attempt}: {last_err}")
                messages = messages[:2]
                next_eff = _step_down_reasoning(cur_eff)
                if next_eff != cur_eff:
                    self.log(f"  [{task}] stepping down reasoning_effort {cur_eff} -> {next_eff}")
                    cur_eff = next_eff
                continue
            except Exception as e:  # network / server errors
                last_err = f"request failed: {e}"
                self.log(f"  [{task}] attempt {attempt}: {last_err}")
                time.sleep(5 * attempt)
                continue
            try:
                obj = validate(extract_json(reply))
                self.log(f"  [{task}] ok (attempt {attempt}, {time.time() - t0:.0f}s)")
                return obj
            except Exception as e:
                last_err = f"invalid reply: {e}"
                self.log(f"  [{task}] attempt {attempt}: {last_err}")
                messages = messages[:2] + [
                    {"role": "assistant", "content": (reply or "")[-4000:]},
                    {"role": "user", "content": f"That reply was not usable: {e}. Reply again with ONLY the JSON object in the exact format requested, no other text."}]
        raise LLMError(f"[{task}] failed after {retries} attempts: {last_err}")

    # ---- mock -------------------------------------------------------------
    def _mock_reply(self, task, mock_fn):
        """Test mode: first call per task returns junk (exercises the retry path),
        later calls return mock_fn()'s object wrapped in <think> + a code fence."""
        if task not in self._mock_seen:
            self._mock_seen.add(task)
            return "Sure! Here are my picks: start at around 1:02:03, it's hilarious."
        obj = mock_fn() if mock_fn else {}
        return "<think>mock reasoning</think>\nHere you go:\n```json\n" + json.dumps(obj) + "\n```"


def check_server(cfg):
    """Return (ok, message, model_ids). Uses GET /v1/models (does not load a model)."""
    if requests is None:
        return False, "requests not installed", []
    try:
        r = requests.get(cfg["base_url"].rstrip("/") + "/models", timeout=15, headers=_headers(cfg))
        r.raise_for_status()
        ids = [m.get("id") for m in r.json().get("data", [])]
        ok = cfg["model"] in ids
        return ok, ("model found" if ok else f"model {cfg['model']} not in {ids}"), ids
    except Exception as e:
        base = cfg["base_url"].rstrip("/")
        return False, (
            f"llama-swap not reachable at {cfg['base_url']}: {e}. "
            f"Check with: curl -s {base}/models and ensure your llama-swap server is running."
        ), []


def running_models(cfg):
    """Model ids currently loaded in llama-swap (GET /running). Empty list if unknown."""
    if requests is None:
        return []
    try:
        base = cfg["base_url"].rstrip("/")
        # base_url is .../v1; /running is on the llama-swap root
        root = base[:-3] if base.endswith("/v1") else base
        r = requests.get(root + "/running", timeout=10, headers=_headers(cfg))
        r.raise_for_status()
        data = r.json()
        items = data.get("running") if isinstance(data, dict) else data
        out = []
        for it in items or []:
            if isinstance(it, dict) and it.get("model"):
                out.append(it["model"])
            elif isinstance(it, str):
                out.append(it)
        return out
    except Exception:
        return []


def unload_model(cfg, model_id):
    """Unload one model via POST /api/models/unload/<id>. Does not use GET /unload."""
    if requests is None:
        raise LLMError("python 'requests' not installed")
    base = cfg["base_url"].rstrip("/")
    root = base[:-3] if base.endswith("/v1") else base
    r = requests.post(f"{root}/api/models/unload/{model_id}", timeout=60, headers=_headers(cfg))
    if r.status_code not in (200, 204):
        raise LLMError(f"llama-swap unload {model_id} HTTP {r.status_code}: {r.text[:300]}")
