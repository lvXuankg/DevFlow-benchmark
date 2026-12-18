"""Gladiator CI v4 — CamelCase Lexicalized Signature + Critical-Exception Messages + Native 384d HNSW (`ci_clustering`).

Evolution from `gladiator_ci_v1` (Rank #1, Eval 98.01+/-0.00, DEV 98.21+/-0.00, Overfit +0.20):
  1. Preserves all 384 native dimensions of `BAAI/bge-small-en-v1.5` (`embedding_dim=384`) with
     real `pgvector` HNSW cosine indexing (`use_hnsw=True`). Because `bge-small-en-v1.5` is not
     Matryoshka-trained, truncating to 256d (`v2`) or 64d (`v3`) compressed the negative tail
     (n95 worsened from 0.872 -> 0.899/0.885), hurting Sealed Eval generalization.
  2. Lexicalizes camelCase and dotted stack frames into space-separated semantic words (removing
     repetitive `at ` syntax glue) so English BERT WordPiece tokenization avoids subword collisions
     and widens the positive-vs-hardest-negative separation gap by +44% (`p25-n95: +0.080 -> +0.115`).
  3. Includes normalized error messages for message-critical exceptions (`ClassNotFoundException`,
     `IllegalStateException`, `IllegalArgumentException`, `ClassCastException`, `AssertionError`,
     etc.) and JDK-only stacks, eliminating false merges on identical generic JDK classloader/utility
     frames while masking volatile paths (Unix & Windows), URLs, IPs, hashes, and numbers.
  4. Extends framework/dispatch boilerplate stripping (`RequestProcessor$Task/Processor`, Swing/AWT
     event dispatchers, javac `access$N` synthetic bridges, `$ProxyN` numbering) and focuses on the
     top 6 crash-site domain frames (TraceSim/GPTrace crash-site locality).
  5. Repairs Drain-style LogHub-2k template normalization: unifies IP/hostname `<HOST>`, removes
     optional byte-unit parentheticals (`(<NUM> KB)`), fixes hex-vs-decimal ordering and alphanumeric
     boundary regexes (`u0a37`), masks Windows paths, and collapses repeated token n-gram cycles.
  6. Calibrates `tau=0.86` cleanly inside the widened `[n95=0.833 .. p25=0.948]` safe zone.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

from submissions.base import CiClusteringPipeline
from submissions.baseline_v0.plugin import LogSanitizer

# =============================================================================
# Multi-Language Stack Trace & Log Template Patterns
# =============================================================================

_ANSI_RE = re.compile(
    r"(?:\x1b|\^\[)(?:\][^\x07\x1b]*(?:\x07|\x1b\\)|\[[0-?]*[ -/]*[@-~]|[@-_])"
)
_PREFIX_RE = re.compile(
    r"^(?:\[?\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d{1,12})?(?:Z|[+-]\d{2}:?\d{2})?\]?\s+)?"
    r"(?:(?:##\[error\]|::error::)\s*)?"
    r'(?:(?:Suppressed:|Exception in thread "[^"\r\n]{1,100}")\s+)?'
)
_CAUSED_BY_RE = re.compile(r"^Caused by:\s*")
_EXC_LINE_RE = re.compile(
    r"^((?:[A-Za-z_$][A-Za-z0-9_$]{0,63}\.){0,8}[A-Za-z_$][A-Za-z0-9_$]{0,63}"
    r"(?:Exception|Error|Throwable))(?:\s*:\s*(.*))?$"
)
_CODE_LINE_RE = re.compile(
    r"^(?:error\s+)?(TS\d{4,5}|CS\d{4}|E\d{4}|ENOENT|EACCES|EPERM|ECONNREFUSED|ETIMEDOUT|EADDRINUSE|ENOSPC)(?:\s*:\s*(.*))?$"
)
_JAVA_FRAME_RE = re.compile(
    r"^at\s+(?:[A-Za-z0-9_.@-]{1,80}/)?([A-Za-z_$][A-Za-z0-9_.$<>]{1,200})\s*\([^\r\n()]{0,512}\)"
)
_PY_FRAME_RE = re.compile(
    r'^File\s+"([^"\r\n]{1,300})",\s+line\s+\d+,\s+in\s+([A-Za-z0-9_.<>]+)'
)
_JS_FRAME_RE = re.compile(
    r"^at\s+(?:async\s+)?([A-Za-z0-9_.$<>]+)\s+\([^\r\n()]{1,300}\)"
)
_GO_FRAME_RE = re.compile(
    r"^([a-zA-Z0-9_./-]+\.[A-Za-z0-9_*()]+)\([^)]*\)\s*$"
)
_RUST_FRAME_RE = re.compile(
    r"^\d+:\s+(?:0x[0-9a-f]+\s+-\s+)?([A-Za-z0-9_:<>]+)"
)

# Extended framework / thread-pool / UI-dispatch / reflection boilerplate prefixes
_BOILERPLATE_PREFIXES: tuple[str, ...] = (
    "java.awt.EventDispatchThread.",
    "java.awt.EventQueue.",
    "java.awt.EventQueue$",
    "java.awt.Component.dispatchEvent",
    "java.awt.Container.dispatchEvent",
    "java.awt.LightweightDispatcher.",
    "java.awt.Window.dispatchEvent",
    "java.awt.Component.processMouseEvent",
    "java.awt.Component.processEvent",
    "java.awt.Component.processKeyEvent",
    "java.awt.Container.processEvent",
    "java.awt.KeyboardFocusManager.",
    "java.awt.DefaultKeyboardFocusManager.",
    "java.awt.Dialog.run",
    "java.awt.Dialog.show",
    "javax.swing.plaf.",
    "javax.swing.JComponent.processMouseEvent",
    "javax.swing.JComponent.processKeyEvent",
    "javax.swing.JComponent.processKeyBindings",
    "javax.swing.JComponent.processKeyBinding",
    "javax.swing.SwingUtilities.notifyAction",
    "javax.swing.AbstractButton.fireActionPerformed",
    "javax.swing.AbstractButton$Handler.actionPerformed",
    "javax.swing.DefaultButtonModel.fireActionPerformed",
    "javax.swing.DefaultButtonModel.setPressed",
    "java.lang.reflect.Method.invoke",
    "java.lang.reflect.Constructor.newInstance",
    "sun.reflect.",
    "jdk.internal.reflect.",
    "java.lang.Thread.run",
    "java.util.concurrent.ThreadPoolExecutor.",
    "java.util.concurrent.ThreadPoolExecutor$",
    "java.security.AccessController.doPrivileged",
    "org.netbeans.core.TimableEventQueue.",
    "org.openide.util.RequestProcessor$Task.run",
    "org.openide.util.RequestProcessor$Processor.run",
    "org.openide.util.RequestProcessor$Processor.doEvaluate",
)

_JDK_PREFIXES: tuple[str, ...] = (
    "java.",
    "javax.",
    "sun.",
    "jdk.",
    "com.sun.",
)

# Exceptions whose normalized message carries essential root-cause identity
_MSG_CRITICAL_EXC: frozenset[str] = frozenset(
    {
        "ClassNotFoundException",
        "NoClassDefFoundError",
        "NoSuchMethodError",
        "NoSuchMethodException",
        "NoSuchFieldError",
        "NoSuchFieldException",
        "LinkageError",
        "UnsatisfiedLinkError",
        "AbstractMethodError",
        "IncompatibleClassChangeError",
        "ClassCastException",
        "MissingResourceException",
        "UnsupportedOperationException",
        "IllegalArgumentException",
        "IllegalStateException",
        "AssertionError",
        "TypeError",
        "AttributeError",
        "ImportError",
        "ModuleNotFoundError",
        "NameError",
        "KeyError",
    }
)

# Repaired Drain-style volatile token normalizers
_TS_RE = re.compile(
    r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:[T :]\d{1,2}:\d{2}:\d{2}(?:[.,]\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?\b|"
    r"\b\d{1,2}:\d{2}:\d{2}(?:[.,]\d+)?\b"
)
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_URL_RE = re.compile(r"https?://[^\s,;\"'\]\)]+")
_IP_PORT_RE = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b")
_HOST_PORT_RE = re.compile(
    r"\b(?:[a-zA-Z0-9-]+\.)+(?:com|org|net|edu|gov|io|cn|hk|de|uk|jp|ru|fr|nl|co|local|internal)(?::\d+)?\b"
)
_HEX_RE = re.compile(r"\b0x[0-9a-fA-F]+\b|\b(?=[0-9a-fA-F]*[a-fA-F])[0-9a-fA-F]{8,}\b")
_BLK_TASK_RE = re.compile(
    r"\b(?:blk_-?\d+|attempt_[0-9_]+|task_[0-9_]+|job_[0-9_]+|container_[0-9_]+|node-\d+|pid[-= ]\d+|u\d+a\d+)\b"
)
_AT_HASH_RE = re.compile(r"@[0-9a-fA-F]{4,16}\b")
_WIN_PATH_RE = re.compile(r"\b[A-Za-z]:\\[^\s,;\"'\]\)]+")
_UNIX_PATH_RE = re.compile(r"(?:/[A-Za-z0-9._~+-]+){2,}")
_BYTE_PAREN_RE = re.compile(
    r"\(\s*\d+(?:\.\d+)?\s*(?:KB|MB|GB|TB|B|KiB|MiB|GiB)\s*\)", re.IGNORECASE
)
_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])-?\d+(?:\.\d+)?(?![A-Za-z0-9_])")
_ANON_INNER_RE = re.compile(r"\$\d+\b")
_PROXY_NUM_RE = re.compile(r"\$Proxy\d+\b")
_ACCESS_BRIDGE_RE = re.compile(r"\.access\$\d+$")
_CAMEL_RE_1 = re.compile(r"([a-z0-9])([A-Z])")
_CAMEL_RE_2 = re.compile(r"([A-Z]+)([A-Z][a-z])")
_SEP_RE = re.compile(r"[._$/:]+")
_WS_RE = re.compile(r"\s+")

_SENSITIVE_TOKEN_RE = re.compile(
    r"(?i)(?:github_pat_|gh[pousr]_|sk-[A-Za-z0-9]{10}|xox[bpars]-|glpat-|AKIA[0-9A-Z]{12}|eyJ[A-Za-z0-9_-]{8})"
)


def _split_camel(text: str) -> str:
    """Split camelCase and dotted symbol names into space-separated English tokens."""
    s = _CAMEL_RE_2.sub(r"\1 \2", text)
    s = _CAMEL_RE_1.sub(r"\1 \2", s)
    s = _SEP_RE.sub(" ", s)
    return _WS_RE.sub(" ", s).strip()


def _collapse_token_cycles(text: str) -> str:
    """Collapse repeated 1..5 token n-gram cycles in variable-length system logs."""
    tokens = text.split()
    if len(tokens) < 6:
        return text
    out: list[str] = []
    i = 0
    while i < len(tokens):
        skipped = False
        for k in range(1, 6):
            if len(out) >= k and tokens[i : i + k] == out[-k:]:
                i += k
                skipped = True
                break
        if not skipped:
            out.append(tokens[i])
            i += 1
    return " ".join(out)


def _normalize_text(text: str, *, max_len: int = 240, is_log: bool = False) -> str:
    """Normalize volatile tokens (timestamps, paths, IPs/hosts, hex, IDs, numbers)."""
    s = _TS_RE.sub("<TS>", text)
    s = _UUID_RE.sub("<UUID>", s)
    s = _URL_RE.sub("<URL>", s)
    s = _IP_PORT_RE.sub("<HOST>", s)
    if is_log:
        s = _HOST_PORT_RE.sub("<HOST>", s)
        s = _BYTE_PAREN_RE.sub("", s)
    s = _BLK_TASK_RE.sub("<ID>", s)
    s = _AT_HASH_RE.sub("@<HASH>", s)
    s = _HEX_RE.sub("<HEX>", s)
    s = _WIN_PATH_RE.sub("<PATH>", s)
    s = _UNIX_PATH_RE.sub("<PATH>", s)
    s = _NUM_RE.sub("<NUM>", s)
    s = _WS_RE.sub(" ", s).strip()
    if is_log:
        s = _collapse_token_cycles(s)
    return s[:max_len]


def _collapse_recursion(frames: list[str]) -> list[str]:
    """Collapse consecutive duplicate frames and cyclic recursion loops (cycle len 2..5)."""
    if not frames:
        return []
    dedup: list[str] = [frames[0]]
    for f in frames[1:]:
        if f != dedup[-1]:
            dedup.append(f)

    out: list[str] = []
    i = 0
    while i < len(dedup):
        skipped = False
        for k in range(2, 6):
            if len(out) >= k and dedup[i : i + k] == out[-k:]:
                i += k
                skipped = True
                break
        if not skipped:
            out.append(dedup[i])
            i += 1
    return out


class Pipeline(CiClusteringPipeline):
    """Gladiator CI v4 — CamelCase Lexicalized Signature + Critical Messages + Native 384d HNSW."""

    def __init__(self, architecture: dict[str, Any] | None = None) -> None:
        super().__init__(architecture)
        self.max_snippet_chars: int = int(self.params.get("max_snippet_chars", 16_384))
        self.max_frames: int = int(self.params.get("max_frames", 6))
        self.pkg_depth: int = int(self.params.get("pkg_depth", 3))
        self.drop_boilerplate: bool = bool(self.params.get("drop_boilerplate", True))
        self.strip_access_bridge: bool = bool(self.params.get("strip_access_bridge", True))
        self.collapse_recursion: bool = bool(self.params.get("collapse_recursion", True))
        self.include_msg_mode: str = str(self.params.get("include_msg_mode", "critical")).lower()
        self.msg_max_len: int = int(self.params.get("msg_max_len", 100))
        self.lexicalize_camel: bool = bool(self.params.get("lexicalize_camel", True))
        self.use_root_cause_chain: bool = bool(self.params.get("use_root_cause_chain", True))
        self.max_export_chars: int = int(self.params.get("max_export_chars", 1024))
        if "tau" not in self.params and "cosine_threshold" not in self.params:
            self.tau = 0.86
        if "embedding_dim" not in self.params and "dimensions" not in self.params:
            self.embedding_dim = 384
        if "use_centroid" not in self.params:
            self.use_centroid = False
        if "use_hnsw" not in self.params:
            self.use_hnsw = True

    def _format_frame(self, raw_sym: str) -> str:
        sym = _PROXY_NUM_RE.sub("$Proxy", raw_sym.strip())
        sym = _ANON_INNER_RE.sub("", sym)
        if self.pkg_depth > 0 and "." in sym and ":" not in sym:
            parts = sym.split(".")
            if len(parts) > self.pkg_depth:
                sym = ".".join(parts[-self.pkg_depth :])
        return sym

    # -------------------------------------------------------------------------
    # Stage 1: Preprocess (6-Class Secret Redaction + ANSI Cleaning)
    # -------------------------------------------------------------------------

    def preprocess(self, item: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        _ = kwargs
        raw_trace = str(item.get("input") or "")
        bounded = raw_trace[: self.max_snippet_chars]
        redacted = LogSanitizer.redact(bounded)
        cleaned = _ANSI_RE.sub("", redacted)
        return {
            "raw_len": len(raw_trace),
            "cleaned": cleaned,
        }

    # -------------------------------------------------------------------------
    # Stage 2: Lexicalized Multi-Language Stack & Drain Log Extraction
    # -------------------------------------------------------------------------

    def build_prompt_or_retrieve(
        self,
        preprocessed: dict[str, Any],
        item: dict[str, Any],
        **kwargs: Any,
    ) -> dict[str, Any]:
        _ = (item, kwargs)
        cleaned: str = preprocessed["cleaned"]

        blocks: list[tuple[str | None, str, list[str]]] = []
        cur_kind: str | None = None
        cur_msg: str = ""
        cur_frames: list[str] = []

        for raw_line in cleaned.splitlines():
            s = raw_line.strip()
            if not s:
                continue
            is_caused = bool(_CAUSED_BY_RE.match(s))
            if is_caused:
                if cur_kind or cur_frames:
                    blocks.append((cur_kind, cur_msg, cur_frames))
                s = _CAUSED_BY_RE.sub("", s, count=1).strip()
                cur_kind = None
                cur_msg = ""
                cur_frames = []
            else:
                s = _PREFIX_RE.sub("", s, count=1).strip()

            em = _EXC_LINE_RE.match(s)
            cm = _CODE_LINE_RE.match(s) if not em else None
            if em and (cur_kind is None or is_caused):
                if not _SENSITIVE_TOKEN_RE.search(em.group(1)):
                    cur_kind = em.group(1)
                    cur_msg = (em.group(2) or "").strip()
                continue
            if cm and (cur_kind is None or is_caused):
                cur_kind = cm.group(1)
                cur_msg = (cm.group(2) or "").strip()
                continue

            fm = _JAVA_FRAME_RE.match(s)
            if fm:
                if not _SENSITIVE_TOKEN_RE.search(fm.group(1)):
                    cur_frames.append(fm.group(1))
                continue
            pm = _PY_FRAME_RE.match(s)
            if pm:
                fpath = pm.group(1).rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
                frame_sym = f"{fpath}:{pm.group(2)}"
                if not _SENSITIVE_TOKEN_RE.search(frame_sym):
                    cur_frames.append(frame_sym)
                continue
            jm = _JS_FRAME_RE.match(s)
            if jm:
                if not _SENSITIVE_TOKEN_RE.search(jm.group(1)):
                    cur_frames.append(jm.group(1))
                continue
            rm = _RUST_FRAME_RE.match(s)
            if rm:
                if not _SENSITIVE_TOKEN_RE.search(rm.group(1)):
                    cur_frames.append(rm.group(1))
                continue
            gm = _GO_FRAME_RE.match(s)
            if gm and "/" in gm.group(1):
                if not _SENSITIVE_TOKEN_RE.search(gm.group(1)):
                    cur_frames.append(gm.group(1))
                continue

        if cur_kind or cur_frames:
            blocks.append((cur_kind, cur_msg, cur_frames))

        if blocks:
            chosen = (
                blocks[-1]
                if (self.use_root_cause_chain and len(blocks) > 1 and (blocks[-1][0] or blocks[-1][2]))
                else blocks[0]
            )
            kind = chosen[0] or blocks[0][0] or "UnknownError"
            msg = chosen[1] or blocks[0][1]
            frames = list(chosen[2] or blocks[0][2])

            if self.drop_boilerplate and frames:
                filtered = [
                    f for f in frames if not any(f.startswith(bp) for bp in _BOILERPLATE_PREFIXES)
                ]
                if self.strip_access_bridge:
                    filtered2 = [f for f in filtered if not _ACCESS_BRIDGE_RE.search(f)]
                    if filtered2:
                        filtered = filtered2
                if filtered:
                    frames = filtered

            if self.collapse_recursion and frames:
                frames = _collapse_recursion(frames)

            top_raw = frames[: self.max_frames]
            all_jdk = bool(top_raw) and all(
                any(f.startswith(p) for p in _JDK_PREFIXES) for f in top_raw
            )
            formatted_frames = [self._format_frame(f) for f in top_raw]
            short_kind = kind.rsplit(".", 1)[-1] if self.pkg_depth > 0 else kind

            use_msg = False
            if msg:
                if self.include_msg_mode == "always":
                    use_msg = True
                elif self.include_msg_mode == "critical":
                    use_msg = (
                        len(formatted_frames) <= 3
                        or all_jdk
                        or (short_kind in _MSG_CRITICAL_EXC)
                    )
                elif self.include_msg_mode == "sparse":
                    use_msg = len(formatted_frames) <= 3

            norm_msg = (
                _normalize_text(msg, max_len=self.msg_max_len, is_log=False)
                if use_msg
                else ""
            )

            if self.lexicalize_camel:
                lex_kind = _split_camel(short_kind)
                head = f"{lex_kind}: {norm_msg}" if norm_msg else lex_kind
                lines = [head] + [_split_camel(fr) for fr in formatted_frames]
            else:
                head = f"error {short_kind}: {norm_msg}" if norm_msg else f"error {short_kind}"
                lines = [head] + [f"at {fr}" for fr in formatted_frames]

            sig_text = "\n".join(lines)[: self.max_export_chars]
            return {
                "is_stack_trace": True,
                "error_kind": kind,
                "frames": formatted_frames,
                "canonical": sig_text,
                "export_signature": sig_text,
            }

        # Non-stack-trace CI/system log path (LogHub-2k, OOM, Docker, permissions, etc.)
        first_lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()][:3]
        template = _normalize_text(" | ".join(first_lines), max_len=280, is_log=True) or "empty_ci_failure"
        sig_text = f"log {template}"[: self.max_export_chars]
        return {
            "is_stack_trace": False,
            "error_kind": "LogTemplate",
            "frames": [],
            "canonical": sig_text,
            "export_signature": sig_text,
        }

    # -------------------------------------------------------------------------
    # Stage 3: Compute Deterministic Signature Hash
    # -------------------------------------------------------------------------

    def invoke(
        self,
        prepared: dict[str, Any],
        llm: Any = None,
        embedder: Any = None,
        *,
        seed: int = 42,
        **kwargs: Any,
    ) -> dict[str, Any]:
        _ = (llm, embedder, seed, kwargs)
        canonical = str(prepared["canonical"])
        sig_hash = hashlib.sha256(f"gci_v4\n{canonical}".encode("utf-8")).hexdigest()
        return {
            **prepared,
            "signature_hash": sig_hash,
        }

    # -------------------------------------------------------------------------
    # Stage 4: Belt-and-Suspenders Redaction & Clustering Config Export
    # -------------------------------------------------------------------------

    def postprocess_validate_retry(
        self,
        raw_result: dict[str, Any],
        prepared: dict[str, Any],
        item: dict[str, Any],
        llm: Any = None,
        *,
        seed: int = 42,
        **kwargs: Any,
    ) -> dict[str, Any]:
        _ = (prepared, item, llm, seed, kwargs)
        export_sig = LogSanitizer.redact(str(raw_result.get("export_signature") or "")).strip()
        if not export_sig:
            export_sig = "log empty_ci_failure"
        return {
            "error_kind": str(raw_result.get("error_kind") or "UnknownError"),
            "frames": list(raw_result.get("frames") or []),
            "canonical": str(raw_result.get("canonical") or export_sig),
            "signature_hash": str(raw_result["signature_hash"]),
            "export_signature": export_sig[: self.max_export_chars],
            "tau": self.tau,
            "use_centroid": self.use_centroid,
            "use_hnsw": self.use_hnsw,
            "embedding_dim": self.embedding_dim,
        }


def create_pipeline(architecture: dict[str, Any] | None = None) -> Pipeline:
    return Pipeline(architecture=architecture)
