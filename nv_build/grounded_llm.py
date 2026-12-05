"""
grounded_llm.py -- NeuroVerify v5.0

Two classes:

  WikipediaAutoFetcher  -- auto-detect entities in any text and pull articles
                           (retrieval evidence for the grounded NLI check)
  MultiProviderLLM      -- Groq / OpenAI / Anthropic / Gemini with graceful
                           fallback to a Wikipedia-grounded simulator.

v5 upgrades over v4
-------------------
  * generate() now returns REAL per-token logprobs when the provider
    supports them (OpenAI + Groq via `logprobs=True, top_logprobs=k`).
    Anthropic/Gemini do not expose logprobs -> we mark them unavailable
    instead of fabricating hash-derived "confidence".
  * New sample() method draws N independent higher-temperature completions
    for the self-consistency checker.
  * The simulator no longer emits fake token confidences; it returns
    `logprob_tokens=None` so downstream code correctly reports
    "logprobs unavailable" rather than inventing numbers.

All model names, prompts, timeouts and stopwords come from config.yaml.
"""
from __future__ import annotations

import json
import os
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config import NeuroVerifyConfig


# =============================================================================
# WikipediaAutoFetcher  (retrieval evidence source)
# =============================================================================

class WikipediaAutoFetcher:
    _cache: Dict[str, str] = {}
    _cache_loaded: bool = False
    _cache_dirty: bool = False

    def __init__(self, cfg: NeuroVerifyConfig) -> None:
        self.cfg = cfg
        self.wcfg = cfg.wikipedia
        self.stops = set(cfg.wiki_stopwords())
        self._load_cache()

    # -- cache I/O -------------------------------------------------------------

    def _cache_path(self) -> Path:
        return Path(__file__).parent / str(self.wcfg.cache_file)

    def _load_cache(self) -> None:
        if WikipediaAutoFetcher._cache_loaded:
            return
        WikipediaAutoFetcher._cache_loaded = True
        p = self._cache_path()
        if p.exists():
            try:
                WikipediaAutoFetcher._cache = json.loads(p.read_text("utf-8"))
            except Exception:
                WikipediaAutoFetcher._cache = {}

    def _save_cache(self) -> None:
        if not WikipediaAutoFetcher._cache_dirty:
            return
        try:
            self._cache_path().write_text(
                json.dumps(WikipediaAutoFetcher._cache, ensure_ascii=False), "utf-8"
            )
            WikipediaAutoFetcher._cache_dirty = False
        except Exception as exc:
            print(f"[Wiki] cache save failed: {exc}")

    @classmethod
    def cache_size(cls) -> int:
        return len(cls._cache)

    # -- entity extraction -----------------------------------------------------

    def extract_entities(self, text: str) -> List[str]:
        seen: set = set()
        terms: List[str] = []
        max_n = int(self.wcfg.max_entities)

        def _add(t: str) -> None:
            k = t.lower().strip()
            if k and k not in seen and k not in self.stops and len(k) >= 3:
                seen.add(k)
                terms.append(t.strip().title())

        for m in re.finditer(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b", text):
            _add(m.group(1))

        SKIP = {"The", "This", "That", "What", "When", "Where", "Who", "Which",
                "How", "Did", "Is", "Was", "Are", "Were", "Can", "Will", "Do"}
        for m in re.finditer(r"\b([A-Z][a-zA-Z]{2,})\b", text):
            if m.group(1) not in SKIP:
                _add(m.group(1))

        for w in re.findall(r"\b([a-zA-Z]{3,})\b", text):
            if w.lower() not in self.stops:
                _add(w)

        dv = self.cfg.domain_vocab()
        flat_dv = [w for words in dv.values() for w in words]
        if flat_dv:
            pat = re.compile(
                r"\b(" + "|".join(re.escape(w) for w in flat_dv) + r")\b",
                re.IGNORECASE,
            )
            for m in pat.finditer(text):
                _add(m.group(1))

        return terms[:max_n]

    # -- article fetch ---------------------------------------------------------

    def _fetch_article(self, term: str) -> Optional[str]:
        timeout = int(self.wcfg.timeout_s)
        ua = str(self.wcfg.user_agent)
        max_ch = int(self.wcfg.max_chars)
        min_len = int(self.wcfg.min_article_length)

        for variant in (term, term.title(), term.capitalize()):
            try:
                slug = urllib.parse.quote(variant.replace(" ", "_"))
                req = urllib.request.Request(
                    f"{self.wcfg.summary_url}{slug}",
                    headers={"User-Agent": ua},
                )
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    if r.status == 200:
                        data = json.loads(r.read())
                        txt = data.get("extract", "").strip()
                        if len(txt) >= min_len:
                            return txt[:max_ch]
            except Exception:
                pass

        try:
            params = urllib.parse.urlencode({
                "action": "query", "list": "search",
                "srsearch": term, "format": "json",
                "srlimit": int(self.wcfg.search_limit),
            })
            req2 = urllib.request.Request(
                f"{self.wcfg.search_url}?{params}",
                headers={"User-Agent": ua},
            )
            with urllib.request.urlopen(req2, timeout=timeout) as r2:
                hits = json.loads(r2.read()).get("query", {}).get("search", [])
                for hit in hits:
                    result = self._fetch_article(hit["title"])
                    if result:
                        return result
        except Exception:
            pass
        return None

    # -- main API -------------------------------------------------------------

    def run(self, query: str) -> Dict[str, Any]:
        terms = self.extract_entities(query)
        articles: Dict[str, str] = {}

        for term in terms:
            key = term.lower().strip()
            if key in WikipediaAutoFetcher._cache:
                if WikipediaAutoFetcher._cache[key]:
                    articles[term] = WikipediaAutoFetcher._cache[key]
            else:
                txt = self._fetch_article(term)
                WikipediaAutoFetcher._cache[key] = txt or ""
                WikipediaAutoFetcher._cache_dirty = True
                if txt:
                    articles[term] = txt

        self._save_cache()
        combined = "\n\n".join(f"[Wikipedia: {k}]\n{v}" for k, v in articles.items())

        return {
            "entities_searched": terms,
            "articles_found": list(articles.keys()),
            "article_count": len(articles),
            "combined_context": combined,
            "articles": {k: v[:600] for k, v in articles.items()},
            "cache_total": WikipediaAutoFetcher.cache_size(),
        }


# =============================================================================
# MultiProviderLLM
# =============================================================================

class MultiProviderLLM:
    """
    Connects to whichever LLM has a valid API key (priority in config).
    Falls back to a Wikipedia-grounded simulator if no key is found.
    """

    _preferred: Optional[str] = None
    # Providers whose SDK exposes usable per-token logprobs:
    _LOGPROB_PROVIDERS = {"openai", "groq"}

    def __init__(self, cfg: NeuroVerifyConfig) -> None:
        self.cfg = cfg
        self.wiki = WikipediaAutoFetcher(cfg)
        self.backend, self.client = self._init()

    @property
    def api_available(self) -> bool:
        return self.backend != "simulator"

    @property
    def supports_logprobs(self) -> bool:
        return self.backend in self._LOGPROB_PROVIDERS

    # -- initialisation --------------------------------------------------------

    def _init(self) -> Tuple[str, Any]:
        pref = MultiProviderLLM._preferred
        order = [pref] if pref and pref != "simulator" else []
        order += [n for n in self.cfg.llm_priority() if n not in order]

        for name in order:
            try:
                prov = self.cfg.provider(name)
                key = os.environ.get(str(prov.env_key), "").strip()
                if not key:
                    continue
                client = self._build(name, prov, key)
                if client:
                    print(f"[LLM] ok {prov.label} ({prov.model})")
                    return name, client
            except Exception as exc:
                print(f"[LLM] {name} failed: {exc}")

        if pref == "simulator":
            return "simulator", None
        print("[LLM] No API key found -- Wikipedia+KB simulator active")
        return "simulator", None

    def _build(self, name: str, prov: Any, key: str) -> Any:
        if name == "groq":
            from groq import Groq
            return Groq(api_key=key)
        if name == "openai":
            import openai
            return openai.OpenAI(api_key=key)
        if name == "anthropic":
            import anthropic
            return anthropic.Anthropic(api_key=key)
        if name == "gemini":
            import google.generativeai as genai
            genai.configure(api_key=key)
            return genai.GenerativeModel(str(prov.model))
        return None

    def reload(self, preferred: Optional[str] = None) -> str:
        MultiProviderLLM._preferred = preferred
        self.backend, self.client = self._init()
        return self.backend

    # -- public generation API -------------------------------------------------

    def generate(self, query: str, inject_false: bool = False) -> Dict[str, Any]:
        """
        Produce a grounded factual answer.

        Returns dict with keys:
          text            : str
          logprob_tokens  : list[{token, logprob, top_logprobs}] | None
          backend         : str
          api_used        : bool
          wiki_data       : dict
        """
        wiki_data = self.wiki.run(query)
        ctx = wiki_data.get("combined_context", "")
        if self.api_available:
            return self._api_generate(query, inject_false, wiki_data, ctx)
        return self._sim_generate(query, wiki_data)

    def verify_claim(self, text: str) -> Dict[str, Any]:
        wiki_data = self.wiki.run(text)
        if self.api_available:
            return self._api_verify(text, wiki_data)
        return self._sim_verify(text, wiki_data)

    def sample(self, query: str, temperature: float, n: int) -> List[str]:
        """
        Draw `n` independent completions at `temperature` for self-consistency.
        Returns [] when no real backend is available.
        """
        if not self.api_available:
            return []
        prompts = self.cfg.llm.prompts
        system = str(prompts.generate_system)
        prompt = str(prompts.generate_plain).format(query=query)
        out: List[str] = []
        for _ in range(max(1, n)):
            try:
                txt, _ = self._call(prompt, system, temperature=temperature,
                                    want_logprobs=False)
                if txt:
                    out.append(txt)
            except Exception as exc:
                print(f"[LLM] sample error: {exc}")
                break
        return out

    # -- API calls -------------------------------------------------------------

    def _api_generate(self, query: str, inject_false: bool,
                      wiki_data: dict, ctx: str) -> Dict[str, Any]:
        try:
            prompts = self.cfg.llm.prompts
            system = str(prompts.generate_system)
            if inject_false:
                system += str(prompts.inject_false_suffix)
            if ctx:
                prompt = str(prompts.generate_with_context).format(
                    context=ctx[:1200], query=query)
            else:
                prompt = str(prompts.generate_plain).format(query=query)

            text, logprob_tokens = self._call(prompt, system, want_logprobs=True)
            return self._pack(text, logprob_tokens, wiki_data)
        except Exception as exc:
            print(f"[LLM] API error ({self.backend}): {exc} -- simulator fallback")
            return self._sim_generate(query, wiki_data)

    def _api_verify(self, text: str, wiki_data: dict) -> Dict[str, Any]:
        try:
            prompts = self.cfg.llm.prompts
            raw, logprob_tokens = self._call(
                str(prompts.verify_template).format(text=text),
                str(prompts.verify_system),
                want_logprobs=True,
            )
            return self._pack(raw, logprob_tokens, wiki_data, direct=True)
        except Exception as exc:
            print(f"[LLM] verify error: {exc}")
            return self._sim_verify(text, wiki_data)

    def _call(self, prompt: str, system: str,
              temperature: Optional[float] = None,
              want_logprobs: bool = False) -> Tuple[str, Optional[List[Dict]]]:
        """
        Returns (text, logprob_tokens). logprob_tokens is None if the provider
        does not expose them or want_logprobs is False.
        """
        prov = self.cfg.provider(self.backend)
        model = str(prov.model)
        max_tok = int(prov.max_tokens)
        temp = float(temperature if temperature is not None
                     else prov.get("temperature", 0.2))
        msgs = [{"role": "user", "content": prompt}]

        if self.backend in ("groq", "openai"):
            kwargs: Dict[str, Any] = dict(
                model=model, max_tokens=max_tok, temperature=temp,
                messages=[{"role": "system", "content": system}] + msgs,
            )
            if want_logprobs:
                kwargs["logprobs"] = True
                kwargs["top_logprobs"] = int(
                    self.cfg.get("token_uncertainty.top_logprobs", 5))
            r = self.client.chat.completions.create(**kwargs)
            text = r.choices[0].message.content or ""
            lp = self._extract_openai_logprobs(r) if want_logprobs else None
            return text, lp

        if self.backend == "anthropic":
            r = self.client.messages.create(
                model=model, max_tokens=max_tok, temperature=temp,
                system=system, messages=msgs)
            return (r.content[0].text if r.content else ""), None  # no logprobs

        if self.backend == "gemini":
            r = self.client.generate_content(f"{system}\n\n{prompt}")
            return (r.text or ""), None  # no logprobs

        return "", None

    @staticmethod
    def _extract_openai_logprobs(response: Any) -> Optional[List[Dict]]:
        """Parse OpenAI/Groq chat-completion logprobs into our token format."""
        try:
            content = response.choices[0].logprobs.content
        except Exception:
            return None
        if not content:
            return None
        out: List[Dict[str, Any]] = []
        for tok in content:
            top = {}
            try:
                for alt in (tok.top_logprobs or []):
                    top[alt.token] = float(alt.logprob)
            except Exception:
                top = {}
            out.append({
                "token": tok.token,
                "logprob": float(tok.logprob),
                "top_logprobs": top,
            })
        return out or None

    # -- simulator -------------------------------------------------------------

    def _sim_generate(self, query: str, wiki_data: dict) -> Dict[str, Any]:
        """
        Grounded simulator: echoes the retrieved Wikipedia summary as the
        "model answer". Returns logprob_tokens=None (honest: no real logprobs).
        """
        arts = wiki_data.get("articles", {})
        if arts:
            first = next(iter(arts.values()), "")
            if first and len(first) > 80:
                sents = re.split(r"(?<=[.!?])\s+", first.strip())
                text = " ".join(sents[:4])
                return self._pack(text, None, wiki_data)
        text = (f"No Wikipedia article found for "
                f"'{query.rstrip('?.!').strip()}'. Add an API key for "
                f"LLM-powered analysis with token logprobs.")
        return self._pack(text, None, wiki_data)

    def _sim_verify(self, text: str, wiki_data: dict) -> Dict[str, Any]:
        # The grounded simulator does not itself judge -- the NLI + graph
        # modules in the kernel do. It just echoes the claim for downstream
        # checks, with no fabricated logprobs.
        return self._pack(text, None, wiki_data, direct=True)

    # -- helpers ---------------------------------------------------------------

    def _pack(self, text: str, logprob_tokens: Optional[List[Dict]],
              wiki_data: dict, direct: bool = False) -> Dict[str, Any]:
        return {
            "text": text,
            "logprob_tokens": logprob_tokens,
            "logprobs_available": logprob_tokens is not None,
            "direct_mode": direct,
            "api_used": self.api_available,
            "backend": self.backend,
            "wiki_data": wiki_data,
        }

    # -- class-level management ------------------------------------------------

    @classmethod
    def list_backends(cls, cfg: NeuroVerifyConfig) -> List[Dict[str, Any]]:
        out = []
        for name in cfg.llm_priority():
            prov = cfg.provider(name)
            has_key = bool(os.environ.get(str(prov.env_key), "").strip())
            out.append({
                "id": name, "label": str(prov.label), "model": str(prov.model),
                "env_var": str(prov.env_key), "available": has_key,
                "active": name == cls._preferred,
                "exposes_logprobs": name in cls._LOGPROB_PROVIDERS,
            })
        no_keys = not any(
            os.environ.get(str(cfg.provider(n).env_key), "").strip()
            for n in cfg.llm_priority()
        )
        out.append({
            "id": "simulator", "label": "KB+Wiki Simulator (no key needed)",
            "model": "built-in", "env_var": "", "available": True,
            "active": cls._preferred is None and no_keys,
            "exposes_logprobs": False,
        })
        return out

    @classmethod
    def switch_backend(cls, backend_id: str, cfg: NeuroVerifyConfig) -> Dict[str, Any]:
        valid = list(cfg.llm_priority()) + ["simulator", "auto"]
        if backend_id not in valid:
            return {"ok": False, "error": f"Unknown backend: {backend_id}"}
        cls._preferred = None if backend_id == "auto" else backend_id
        return {"ok": True, "backend": backend_id}
