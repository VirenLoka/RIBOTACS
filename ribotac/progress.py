"""Live training monitor.

Training here runs under nohup with stdout redirected to a file, so a
carriage-return progress bar (tqdm and friends) would render the log unreadable
-- thousands of overwritten partial lines. This writes three things instead:

  * an in-place multi-line panel, when stdout really is a terminal;
  * an atomically-replaced snapshot file, so `cat`/`watch` on it always shows a
    complete, current panel no matter when it is read;
  * a compact append-only line to stdout at a fixed interval, which is what
    ends up in the log and stays greppable afterwards.

Nothing here touches training state; the monitor only reads what it is handed.
"""
from __future__ import annotations

import os
import shutil
import sys
import time
from collections import deque

BLOCKS = "▁▂▃▄▅▆▇█"
FILL, HEAD, EMPTY = "━", "╸", "─"


def _fmt_time(sec: float) -> str:
    if sec != sec or sec in (float("inf"), float("-inf")) or sec < 0:
        return "--:--:--"
    sec = int(sec)
    return f"{sec//3600:02d}:{(sec%3600)//60:02d}:{sec%60:02d}"


def _fmt_num(x: float) -> str:
    for unit, div in (("T", 1e12), ("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(x) >= div:
            return f"{x/div:.2f}{unit}"
    return f"{x:.0f}"


def sparkline(vals, width: int = 40) -> str:
    """ASCII sparkline over the last `width` values, scaled to their own range."""
    v = list(vals)[-width:]
    if len(v) < 2:
        return ""
    lo, hi = min(v), max(v)
    if hi - lo < 1e-12:
        return BLOCKS[0] * len(v)
    return "".join(BLOCKS[min(len(BLOCKS) - 1,
                              int((x - lo) / (hi - lo) * (len(BLOCKS) - 1)))]
                   for x in v)


class TrainingMonitor:
    """Render progress and live statistics for a fixed-length training run."""

    def __init__(self, total: int, desc: str = "train",
                 status_path: str | None = None, log_every: int = 200,
                 render_every: float = 0.25, history: int = 240):
        self.total = max(1, total)
        self.desc = desc
        self.status_path = status_path
        self.log_every = log_every
        self.render_every = render_every
        self.t0 = time.time()
        self.loss_hist: deque[float] = deque(maxlen=history)
        self.val_hist: list[tuple[int, float]] = []
        self.ema: float | None = None
        self.step = 0
        self.stats: dict[str, object] = {}
        self.events: deque[str] = deque(maxlen=4)
        self._last_render = 0.0
        self._lines_drawn = 0
        self._tty = sys.stdout.isatty()
        if status_path:
            os.makedirs(os.path.dirname(status_path), exist_ok=True)

    # ---------------------------------------------------------------- public
    def event(self, text: str) -> None:
        """Record a notable moment (new best, divergence warning, ...)."""
        self.events.append(f"[{_fmt_time(time.time()-self.t0)}] {text}")

    def update(self, step: int, loss: float | None = None, **stats) -> None:
        self.step = step
        if loss is not None:
            self.loss_hist.append(loss)
            self.ema = loss if self.ema is None else 0.98 * self.ema + 0.02 * loss
        self.stats.update(stats)
        if "val_loss" in stats and stats["val_loss"] is not None:
            self.val_hist.append((step, float(stats["val_loss"])))
        now = time.time()
        if self._tty and now - self._last_render >= self.render_every:
            self._last_render = now
            self._render_tty()
        if self.status_path and now - self._last_render >= 0 and step % 10 == 0:
            self._write_status()
        if step % self.log_every == 0:
            self._log_line()

    def close(self) -> None:
        if self._tty:
            self._render_tty()
            sys.stdout.write("\n")
        self._write_status()
        self._log_line(force=True)

    # --------------------------------------------------------------- internal
    def _rate(self) -> float:
        el = time.time() - self.t0
        return self.step / el if el > 0 else 0.0

    def _bar(self, width: int) -> str:
        frac = min(1.0, self.step / self.total)
        full = int(frac * width)
        rest = width - full
        if rest > 0:
            return FILL * full + HEAD + EMPTY * (rest - 1)
        return FILL * width

    def _panel(self, width: int) -> list[str]:
        frac = min(1.0, self.step / self.total)
        rate = self._rate()
        el = time.time() - self.t0
        eta = (self.total - self.step) / rate if rate > 0 else float("nan")
        s = self.stats

        bar_w = max(20, min(52, width - 34))
        lines = [
            f"  {self.desc}  {self._bar(bar_w)} {frac*100:5.1f}%  "
            f"{self.step}/{self.total}",
            f"  elapsed {_fmt_time(el)}   eta {_fmt_time(eta)}   "
            f"{rate:5.2f} it/s   {_fmt_num(float(s.get('tokens_per_s', 0)))} tok/s",
        ]

        cur = self.loss_hist[-1] if self.loss_hist else float("nan")
        best = min(self.loss_hist) if self.loss_hist else float("nan")
        ema = self.ema if self.ema is not None else float("nan")
        lines.append(
            f"  loss {cur:7.4f}   ema {ema:7.4f}   best {best:7.4f}   "
            f"lr {float(s.get('lr', 0)):.2e}   |g| {float(s.get('grad', 0)):6.3f}")

        vl = s.get("val_loss")
        bv = s.get("best_val")
        vtxt = f"{float(vl):7.4f}" if vl is not None else "   --  "
        btxt = f"{float(bv):7.4f}" if bv is not None else "   --  "
        lines.append(
            f"  val  {vtxt}   best_val {btxt}   epoch {float(s.get('epoch', 0)):5.2f}"
            f"   seen {_fmt_num(float(s.get('seen', 0)))}   "
            f"gpu {float(s.get('gpu_gb', 0)):5.2f} GB")

        sl = sparkline(self.loss_hist, min(64, max(20, width - 20)))
        if sl:
            lo, hi = min(self.loss_hist), max(self.loss_hist)
            lines.append(f"  loss {lo:.3f} {sl} {hi:.3f}")

        extra = s.get("note")
        if extra:
            lines.append(f"  {extra}")
        for e in self.events:
            lines.append(f"  · {e}")
        return lines

    def _render_tty(self) -> None:
        width = shutil.get_terminal_size((100, 24)).columns
        lines = self._panel(width)
        out = []
        if self._lines_drawn:
            out.append(f"\x1b[{self._lines_drawn}A")
        for ln in lines:
            out.append("\x1b[2K" + ln[:width] + "\n")
        sys.stdout.write("".join(out))
        sys.stdout.flush()
        self._lines_drawn = len(lines)

    def _write_status(self) -> None:
        if not self.status_path:
            return
        body = "\n".join(self._panel(100)) + "\n"
        tmp = f"{self.status_path}.tmp"
        try:
            with open(tmp, "w") as f:
                f.write(body)
            os.replace(tmp, self.status_path)   # atomic: readers see whole panel
        except OSError:
            pass

    def _log_line(self, force: bool = False) -> None:
        if self._tty and not force:
            return
        s = self.stats
        cur = self.loss_hist[-1] if self.loss_hist else float("nan")
        rate = self._rate()
        eta = (self.total - self.step) / rate if rate > 0 else float("nan")
        vl = s.get("val_loss")
        vtxt = f" val {float(vl):.4f}" if vl is not None else ""
        print(f"step {self.step:6d}/{self.total} "
              f"{100*self.step/self.total:5.1f}%  loss {cur:7.4f}  "
              f"ema {(self.ema or float('nan')):7.4f}  "
              f"lr {float(s.get('lr',0)):.2e}  |g| {float(s.get('grad',0)):5.2f}  "
              f"{rate:5.2f} it/s  gpu {float(s.get('gpu_gb',0)):4.1f}GB  "
              f"ep {float(s.get('epoch',0)):4.2f}  eta {_fmt_time(eta)}{vtxt}",
              flush=True)
