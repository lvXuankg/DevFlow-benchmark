"""Gladiator CI v1 — Multi-Language Secret-Redacted Signature + Log Template Extractor (`ci_clustering`).

Evolution from DevFlow Production Baseline (`v0`, DEV 79.32, Eval 72.90, 0% Vector Coverage):
  Implements Track B Stage 1 (`b1_sig_upgrade`) isolating the signature upgrade while
  holding `embedding_dim=1536`, `tau=0.85`, `use_centroid=False`, `use_hnsw=False`:
    1. Removes `v0`'s 12-JDK `EXPORT_FRAMES` & 31 `EXPORT_CLASSES` allow-lists -> lifts
       Vector Coverage from 0% to 100%, eliminating `hash_only_fragmentation`.
    2. Secret-redacted (`LogSanitizer.redact`) multi-language stack-trace parser supporting
       Java (`Caused by:` root-cause chain resolution), Python, JS/TS, Go, Rust, C/C++, and
       compiler/errno codes (`TS####`, `CS####`, `E####`, `ENOENT`, etc.).
    3. Strips framework/dispatch/reflection boilerplate frames (`EventDispatchThread`,
       `EventQueue`, `Method.invoke`, `sun.reflect`, `jdk.internal`, `Thread.run`,
       `ThreadPoolExecutor`, `AccessController`, Swing PLAF) while preserving domain frames.
    4. Collapses recursive frame cycles (1-5 frame cycles for `StackOverflowError`).
    5. Keeps up to 10 normalized 3-segment frames (`pkg.Class.method`, stripping anonymous
       inner-class numbers `$1` and shared deep vendor prefixes that cause cross-bug false merges)
       plus sparse normalized error message (included when frames <= 3 so dynamic instance
       details in rich traces never fragment duplicate crashes).
    6. Handles non-stack-trace CI/system logs (LogHub-2k, OOM, Docker, network timeouts)
       via Drain-style variable masking (`<TS>`, `<UUID>`, `<IP>`, `<ID>`, `<HEX>`, `<PATH>`,
       `<NUM>`) into canonical `log <template>` signatures.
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

# Framework / reflection / event-loop boilerplate prefixes (never strip all frames)
_BOILERPLATE_PREFIXES: tuple[str, ...] = (
    "java.awt.EventDispatchThread.",
    "java.awt.EventQueue.",
    "java.awt.EventQueue$",
    "java.awt.Component.dispatchEvent",
    "java.awt.Container.dispatchEvent",
    "java.awt.LightweightDispatcher.",
    "java.awt.Window.dispatchEvent",
    "javax.swing.plaf.",
    "java.lang.reflect.Method.invoke",
    "java.lang.reflect.Constructor.newInstance",
    "sun.reflect.",
    "jdk.internal.reflect.",
    "java.lang.Thread.run",
    "java.util.concurrent.ThreadPoolExecutor.",
    "java.util.concurrent.ThreadPoolExecutor$",
    "java.security.AccessController.doPrivileged",
    "org.netbeans.core.TimableEventQueue.",
)

# Drain-style volatile token normalizers for error messages & non-stack-trace logs
_TS_RE = re.compile(
    r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:[T :]\d{1,2}:\d{2}:\d{2}(?:[.,]\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?\b|"
    r"\b\d{1,2}:\d{2}:\d{2}(?:[.,]\d+)?\b"
)
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_IP_PORT_RE = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b")
_HEX_RE = re.compile(r"\b0x[0-9a-fA-F]+\b|\b[0-9a-fA-F]{8,}\b")
_BLK_TASK_RE = re.compile(
    r"\b(?:blk_-?\d+|attempt_[0-9_]+|task_[0-9_]+|job_[0-9_]+|container_[0-9_]+|node-\d+|pid[-= ]\d+)\b"
)
_AT_HASH_RE = re.compile(r"@[0-9a-fA-F]{4,16}\b")
_PATH_RE = re.compile(r"(?:/[A-Za-z0-9._-]+){2,}")
_NUM_RE = re.compile(r"(?<![A-Za-z_])-?\d+(?:\.\d+)?(?![A-Za-z_])")
_ANON_INNER_RE = re.compile(r"\$\d+\b")
_WS_RE = re.compile(r"\s+")

_SENSITIVE_TOKEN_RE = re.compile(
    r"(?i)(?:github_pat_|gh[pousr]_|sk-[A-Za-z0-9]{10}|xox[bpars]-|glpat-|AKIA[0-9A-Z]{12}|eyJ[A-Za-z0-9_-]{8})"
)


def _normalize_text(text: str, *, max_len: int = 240) -> str:
    s = _TS_RE.sub("<TS>", text)
    s = _UUID_RE.sub("<UUID>", s)
    s = _IP_PORT_RE.sub("<IP>", s)
    s = _BLK_TASK_RE.sub("<ID>", s)
    s = _AT_HASH_RE.sub("@<HASH>", s)
    s = _HEX_RE.sub("<HEX>", s)
    s = _PATH_RE.sub("<PATH>", s)
    s = _NUM_RE.sub("<NUM>", s)
    s = _WS_RE.sub(" ", s).strip()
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
    """Gladiator CI v1 — Track B1 Upgraded Multi-Language Failure Signature Pipeline."""

    def __init__(self, architecture: dict[str, Any] | None = None) -> None:
        super().__init__(architecture)
        self.max_snippet_chars: int = int(self.params.get("max_snippet_chars", 16_384))
        self.max_frames: int = int(self.params.get("max_frames", 10))
        self.pkg_depth: int = int(self.params.get("pkg_depth", 3))
        self.drop_boilerplate: bool = bool(self.params.get("drop_boilerplate", True))
        self.collapse_recursion: bool = bool(self.params.get("collapse_recursion", True))
        self.include_msg_mode: str = str(self.params.get("include_msg_mode", "sparse")).lower()
        self.use_root_cause_chain: bool = bool(self.params.get("use_root_cause_chain", True))
        self.max_export_chars: int = int(self.params.get("max_export_chars", 1024))

    def _format_frame(self, raw_sym: str) -> str:
        sym = _ANON_INNER_RE.sub("", raw_sym.strip())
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
    # Stage 2: Multi-Language Stack Parsing + Boilerplate/Recursion Reduction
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
                if filtered:
                    frames = filtered

            if self.collapse_recursion and frames:
                frames = _collapse_recursion(frames)

            formatted_frames = [self._format_frame(f) for f in frames[: self.max_frames]]
            short_kind = kind.rsplit(".", 1)[-1] if self.pkg_depth > 0 else kind

            use_msg = (
                self.include_msg_mode == "full"
                or self.include_msg_mode == "short"
                or (self.include_msg_mode == "sparse" and len(formatted_frames) <= 3)
            )
            lines: list[str] = []
            if use_msg and msg:
                max_m = 64 if self.include_msg_mode == "short" else 120
                norm_msg = _normalize_text(msg, max_len=max_m)
                lines.append(f"error {short_kind}: {norm_msg}" if norm_msg else f"error {short_kind}")
            else:
                lines.append(f"error {short_kind}")
            for fr in formatted_frames:
                lines.append(f"at {fr}")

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
        template = _normalize_text(" | ".join(first_lines), max_len=280) or "empty_ci_failure"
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
        sig_hash = hashlib.sha256(f"gci_v1\n{canonical}".encode("utf-8")).hexdigest()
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
