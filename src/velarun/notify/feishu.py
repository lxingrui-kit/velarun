#!/usr/bin/env python3
"""Feishu (Lark) custom bot webhook notifications (pure stdlib).

Supports signed webhooks (`FEISHU_SECRET`) with automatic clock-skew calibration
on Feishu error code 19021, retry with backoff, and structured lifecycle
notifications (`stage`, `fail`, `warn`, `shutdown`). Failures never raise into
caller workflows.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Iterable, Protocol, runtime_checkable

TIMEOUT_S = 10
RETRIES = 3

_ANSI = re.compile(r"\x1b\[[0-9;]*m")


@runtime_checkable
class Notifier(Protocol):
    def send(self, text: str, title: str | None = None, dry_run: bool = False) -> bool: ...
    def stage(
        self,
        name: str,
        elapsed_s: float,
        total_s: float | None = None,
        run_id: str | None = None,
        detail: str = "",
        dry_run: bool = False,
    ) -> bool: ...
    def fail(
        self,
        where: str,
        detail: str = "",
        total_s: float | None = None,
        run_id: str | None = None,
        dry_run: bool = False,
    ) -> bool: ...
    def warn(
        self,
        where: str,
        detail: str = "",
        run_id: str | None = None,
        dry_run: bool = False,
    ) -> bool: ...
    def shutdown(
        self,
        rc: int = 0,
        total_s: float | None = None,
        run_id: str | None = None,
        detail: str = "",
        dry_run: bool = False,
        keep: bool = False,
    ) -> bool: ...


def _plain(text: str) -> str:
    return _ANSI.sub("", text)


def _date_skew(url: str) -> float:
    """Return peer clock minus local clock in seconds (0.0 on failure)."""
    try:
        from email.utils import parsedate_to_datetime
        from urllib.parse import urlsplit

        u = urlsplit(url)
        req = urllib.request.Request(f"{u.scheme}://{u.netloc}/", method="HEAD")
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
            d = resp.headers.get("Date")
        return parsedate_to_datetime(d).timestamp() - time.time() if d else 0.0
    except Exception:
        return 0.0


def _sign(secret: str, timestamp: int) -> str:
    key = f"{timestamp}\n{secret}".encode("utf-8")
    return base64.b64encode(
        hmac.new(key, b"", digestmod=hashlib.sha256).digest()
    ).decode("utf-8")


def tail(path: str, lines: int = 8) -> str:
    """Read last N lines from a log file; returns empty string on error."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            buf = f.readlines()[-lines:]
        return "".join(buf).strip()
    except OSError:
        return ""


def fmt_dur(sec: float | int | None) -> str:
    """Format seconds as human-readable duration (`3h41m`, `12m05s`, `45s`)."""
    try:
        s = int(round(float(sec)))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "?"
    if s < 0:
        s = 0
    if s >= 3600:
        h, rest = divmod(s, 3600)
        return f"{h}h{rest // 60:02d}m"
    if s >= 60:
        return f"{s // 60}m{s % 60:02d}s"
    return f"{s}s"


class FeishuNotifier:
    """Stateful Feishu webhook notifier parameterized by project name & env."""

    def __init__(
        self,
        project_name: str | None = None,
        webhook: str | None = None,
        secret: str | None = None,
        run_id: str | None = None,
    ) -> None:
        self.project_name = (
            project_name
            or os.environ.get("VR_PROJECT_NAME")
            or "velarun"
        ).strip()
        self._webhook = webhook
        self._secret = secret
        self._run_id_default = run_id
        self._plan: list[str] = []

    def webhook(self) -> str:
        if self._webhook is not None:
            return self._webhook.strip()
        return os.environ.get("FEISHU_WEBHOOK", "").strip()

    def secret(self) -> str:
        if self._secret is not None:
            return self._secret.strip()
        return os.environ.get("FEISHU_SECRET", "").strip()

    def run_id(self, run_id: str | None = None) -> str:
        return run_id or self._run_id_default or os.environ.get("VR_RUN_ID") or "unknown"

    def enabled(self) -> bool:
        flag = os.environ.get("VR_NOTIFY", "1")
        return flag != "0" and bool(self.webhook())

    def plan(self, names: Iterable[str]) -> None:
        self._plan = list(names)

    def _progress(self, name: str) -> str:
        if not self._plan:
            return ""
        if name not in self._plan:
            self._plan.append(name)
        return f"[{self._plan.index(name) + 1}/{len(self._plan)}] "

    def build_payload(
        self,
        text: str,
        title: str | None = None,
        skew: float = 0.0,
    ) -> dict:
        full = f"【{title}】\n{text}" if title else text
        payload: dict = {"msg_type": "text", "content": {"text": _plain(full)[:4000]}}
        sec = self.secret()
        if sec:
            ts = int(time.time() + skew)
            payload["timestamp"] = str(ts)
            payload["sign"] = _sign(sec, ts)
        return payload

    def send(self, text: str, title: str | None = None, dry_run: bool = False) -> bool:
        wh = self.webhook()
        payload = self.build_payload(text, title)
        if dry_run:
            print("[notify:dry-run] " + json.dumps(payload, ensure_ascii=False)[:2000])
            return True
        if not wh:
            print("[notify] FEISHU_WEBHOOK 未设置，跳过通知", flush=True)
            return False
        skew = 0.0
        for attempt in range(1, RETRIES + 1):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            try:
                req = urllib.request.Request(
                    wh,
                    data=body,
                    headers={"Content-Type": "application/json; charset=utf-8"},
                )
                with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
                    data = json.loads(resp.read().decode("utf-8", "replace"))
                code = data.get("code", data.get("StatusCode", -1))
                if code == 0:
                    return True
                print(
                    f"[notify] 飞书返回异常 code={code} msg={data.get('msg', '')}",
                    flush=True,
                )
                if code == 19021 and not skew:
                    skew = _date_skew(wh)
                    if abs(skew) >= 60:
                        print(
                            f"[notify] 本地时钟偏了 {skew:+.0f}s，改用对端时间重签",
                            flush=True,
                        )
                        payload = self.build_payload(text, title, skew)
                        continue
                    skew = 0.0
                    print(
                        "[notify] 时钟误差不到 60s，签名仍不过 ⇒ "
                        "FEISHU_SECRET 与这个 webhook 不配对",
                        flush=True,
                    )
                    return False
            except Exception as exc:
                print(
                    f"[notify] 第 {attempt}/{RETRIES} 次发送失败: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
            time.sleep(min(2 ** attempt, 10))
        return False

    def _emit(self, title: str, body: str, dry_run: bool = False) -> bool:
        if dry_run:
            return self.send(body, title=title, dry_run=True)
        if not self.enabled():
            print(
                f"[notify] 跳过（NOTIFY=0 或未设 FEISHU_WEBHOOK）：{title}",
                flush=True,
            )
            return False
        return self.send(body, title=title)

    def stage(
        self,
        name: str,
        elapsed_s: float,
        total_s: float | None = None,
        run_id: str | None = None,
        detail: str = "",
        dry_run: bool = False,
    ) -> bool:
        lines = [
            f"run_id: {self.run_id(run_id)}",
            f"阶段完成：{self._progress(name)}{name}",
            f"本阶段用时：{fmt_dur(elapsed_s)}",
        ]
        if total_s is not None:
            lines.append(f"累计用时：{fmt_dur(total_s)}")
        if detail:
            lines.append(detail)
        return self._emit(f"{self.project_name} 阶段完成", "\n".join(lines), dry_run)

    def fail(
        self,
        where: str,
        detail: str = "",
        total_s: float | None = None,
        run_id: str | None = None,
        dry_run: bool = False,
    ) -> bool:
        lines = [f"run_id: {self.run_id(run_id)}", f"故障阶段：{where}"]
        if detail:
            lines.append("异常：" + str(detail).strip()[:1200])
        if total_s is not None:
            lines.append(f"累计用时：{fmt_dur(total_s)}")
        lines.append("收尾仍会自动执行，随后自动关机。")
        return self._emit(f"{self.project_name} 故障", "\n".join(lines), dry_run)

    def warn(
        self,
        where: str,
        detail: str = "",
        run_id: str | None = None,
        dry_run: bool = False,
    ) -> bool:
        lines = [f"run_id: {self.run_id(run_id)}", f"位置：{where}"]
        if detail:
            lines.append(str(detail).strip()[:1200])
        lines.append("运行仍在继续，这一条只是提前告知。")
        return self._emit(f"{self.project_name} 预警", "\n".join(lines), dry_run)

    def shutdown(
        self,
        rc: int = 0,
        total_s: float | None = None,
        run_id: str | None = None,
        detail: str = "",
        dry_run: bool = False,
        keep: bool = False,
    ) -> bool:
        lines = [f"run_id: {self.run_id(run_id)}"]
        if rc == 0:
            lines.append("全部阶段正常结束（rc=0）")
        else:
            lines.append(f"运行异常结束（rc={rc}）")
        if total_s is not None:
            lines.append(f"总用时：{fmt_dur(total_s)}")
        if detail:
            lines.append(str(detail).strip()[:1200])
        if keep:
            lines.append("保活模式：实例继续运行，无需任何后续操作。")
            return self._emit(f"{self.project_name} 结束", "\n".join(lines), dry_run)
        lines.append("实例即将自动关机，无需任何后续操作。")
        return self._emit(f"{self.project_name} 即将关机", "\n".join(lines), dry_run)


_DEFAULT = FeishuNotifier()


def plan(names: Iterable[str]) -> None:
    _DEFAULT.plan(names)


def enabled() -> bool:
    return _DEFAULT.enabled()


def build_payload(text: str, title: str | None = None, skew: float = 0.0) -> dict:
    return _DEFAULT.build_payload(text, title=title, skew=skew)


def send(text: str, title: str | None = None, dry_run: bool = False) -> bool:
    return _DEFAULT.send(text, title=title, dry_run=dry_run)


def stage(
    name: str,
    elapsed_s: float,
    total_s: float | None = None,
    run_id: str | None = None,
    detail: str = "",
    dry_run: bool = False,
) -> bool:
    return _DEFAULT.stage(
        name,
        elapsed_s,
        total_s=total_s,
        run_id=run_id,
        detail=detail,
        dry_run=dry_run,
    )


def fail(
    where: str,
    detail: str = "",
    total_s: float | None = None,
    run_id: str | None = None,
    dry_run: bool = False,
) -> bool:
    return _DEFAULT.fail(
        where,
        detail=detail,
        total_s=total_s,
        run_id=run_id,
        dry_run=dry_run,
    )


def warn(
    where: str,
    detail: str = "",
    run_id: str | None = None,
    dry_run: bool = False,
) -> bool:
    return _DEFAULT.warn(where, detail=detail, run_id=run_id, dry_run=dry_run)


def shutdown(
    rc: int = 0,
    total_s: float | None = None,
    run_id: str | None = None,
    detail: str = "",
    dry_run: bool = False,
    keep: bool = False,
) -> bool:
    return _DEFAULT.shutdown(
        rc=rc,
        total_s=total_s,
        run_id=run_id,
        detail=detail,
        dry_run=dry_run,
        keep=keep,
    )


_USAGE = """Usage:
  vr-notify "text" [--title TITLE] [--tail FILE[:LINES]] [--project NAME] [--dry-run]
  vr-notify stage NAME ELAPSED_S [--total S] [--detail TEXT] [--run-id X] [--project NAME] [--dry-run]
  vr-notify fail WHERE [--detail TEXT] [--total S] [--run-id X] [--project NAME] [--dry-run]
  vr-notify warn WHERE [--detail TEXT] [--run-id X] [--project NAME] [--dry-run]
  vr-notify shutdown [--rc N] [--total S] [--detail TEXT] [--run-id X] [--keep] [--project NAME] [--dry-run]
"""


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--help" in argv or "-h" in argv:
        print(_USAGE)
        return 0
    dry = "--dry-run" in argv
    keep = "--keep" in argv
    argv = [a for a in argv if a != "--keep"]
    title = detail = run_id = project = None
    total = None
    rc = 0
    tail_spec = None
    pos: list[str] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("--title", "--detail", "--run-id", "--total", "--rc", "--tail", "--project") and i + 1 < len(argv):
            v = argv[i + 1]
            if a == "--title":
                title = v
            elif a == "--detail":
                detail = v
            elif a == "--run-id":
                run_id = v
            elif a == "--total":
                total = float(v)
            elif a == "--rc":
                rc = int(v)
            elif a == "--project":
                project = v
            else:
                tail_spec = v
            i += 2
        elif a == "--dry-run":
            i += 1
        else:
            pos.append(a)
            i += 1
    if tail_spec:
        path, _, n = tail_spec.rpartition(":")
        if not path:
            path, n = tail_spec, "8"
        t = tail(path, int(n))
        if t:
            detail = (detail + "\n" if detail else "") + t
    if not pos:
        print(_USAGE)
        return 2
    notifier = FeishuNotifier(project_name=project) if project else _DEFAULT
    cmd = pos[0]
    if cmd == "stage":
        if len(pos) < 3:
            print(_USAGE)
            return 2
        ok = notifier.stage(
            pos[1],
            float(pos[2]),
            total_s=total,
            run_id=run_id,
            detail=detail or "",
            dry_run=dry,
        )
    elif cmd == "fail":
        ok = notifier.fail(
            pos[1] if len(pos) > 1 else "未知阶段",
            detail=detail or "",
            total_s=total,
            run_id=run_id,
            dry_run=dry,
        )
    elif cmd == "warn":
        ok = notifier.warn(
            pos[1] if len(pos) > 1 else "未知位置",
            detail=detail or "",
            run_id=run_id,
            dry_run=dry,
        )
    elif cmd == "shutdown":
        ok = notifier.shutdown(
            rc=rc,
            total_s=total,
            run_id=run_id,
            detail=detail or "",
            dry_run=dry,
            keep=keep,
        )
    else:
        if detail:
            pos.append(detail)
        ok = notifier.send("\n".join(pos), title=title, dry_run=dry)
    return 0 if (ok or dry) else 1


if __name__ == "__main__":
    sys.exit(main())
