"""Elastic expert cache (XTIER_CACHE_ELASTIC=1): extra hot-expert slots in the GPU memory that only a prefill needs.

Between prefills the memory of their activations (and of SGLang's other transient buffers) lies idle. The partly
cached layers get address space for more slots than they start with (cache/pool.py LayerPool: S slots of address
space, the first `base` mapped for good); free memory backs extra slots, which the adaptive policy fills like any
victim (csrc/mailbox: the usable slots `active`). Before a forward that needs more memory than is free, the extra
slots go back: the policy pauses, a commit kernel applies what it posted, the copies in flight land, the experts of
the released slots leave the residency table (commands without an upload), their granules are unmapped (csrc/mailbox
xtier_mailbox_vmm_*). The arena pointers in the decode graphs never change. After a stretch of decode forwards
without such a forward, free memory backs extra slots again, a few at a time from a background thread.

What a forward needs is learnt from the forwards themselves (the larger of its peak allocated and peak reserved memory
over the amounts before it), kept by its size and context (the tokens the batch's requests hold: attention and
indexer workspaces can grow with it, and a long session must not make every later prefill look large). A need seen
bounds any forward no larger in either; taking the need as growing at most in proportion to the tokens and to the
context, it bounds a larger one too, scaled by both ratios up to XTIER_CACHE_ELASTIC_EXTRAPOLATE (2) times. The
tightest bound is the prediction; a forward no need seen bounds gets every extra slot released. Slots are added only
up to what leaves the usual small prefill (the 75th percentile of the recent needs of forwards up to
XTIER_CACHE_ELASTIC_SMALL, 4096 tokens) room on top of the reserve, so a coding agent's
turns do not release and refill them every time; a large prefill takes seconds and releases in a fraction of one. Only the device's
free memory counts (the allocator's cached blocks can be too fragmented for a forward's large allocations); when it
is short, the allocator's cache is emptied first.

Safety, so that a model never runs out of memory because of the extra slots:
- XTIER_CACHE_ELASTIC_RESERVE_GIB (2): free device memory never given to slots (lazy kernel loads, workspaces);
- before every forward that allocates (prefill, mixed, draft extend) the deficit to its predicted need x
  XTIER_CACHE_ELASTIC_MARGIN (1.25) plus the reserve is released;
- every XTIER_CACHE_ELASTIC_CHECK (16) decode forwards: free memory under XTIER_CACHE_ELASTIC_CRITICAL_GIB (1), also
  once the allocator's cache is emptied, releases every extra slot and stops growing for
  XTIER_CACHE_ELASTIC_COOLDOWN_S (600);
- an out-of-memory error in a forward while extra slots are held releases them all, empties the allocator's cache,
  turns the elastic cache off for the process and runs the forward once more. That keeps the server up, but the second
  run is not the first run: the layers before the error have already updated what a forward updates in place (with an
  injected error, GLM-5.3's indexer tails: the retried prompt's logprobs 0.3 nats worse on average, Qwen3.8's PLE
  state: 0.17; DeepSeek V4.1: no difference from run-to-run noise). So the error is logged and the prefix cache goes as soon
  as the server is idle: what that request computed serves nothing after it. It has not happened in any real run so far.
Per layer (layout): address space for XTIER_CACHE_ELASTIC_MAX (2.0) x its configured slots
(XTIER_CACHE_ELASTIC_MAX_SLOTS: a number), at most every expert; XTIER_CACHE_ELASTIC_BASE (1.0) x them mapped for good.
XTIER_CACHE_ELASTIC_IDLE (32): decode forwards after an allocating one before slots are added again.
XTIER_CACHE_ELASTIC_IDLE_CHUNK (1024): the same after a prefill forward that filled its chunk (--chunked-prefill-size):
the prompt's next chunk follows. With --prefill-decode-interval N another request decodes N steps between two chunks;
slots added then went back before every chunk (2026-11-10, DeepSeek V4.1, N = 150: 8.4 GiB released and uploaded again
at each of ten chunks).
XTIER_CACHE_ELASTIC_EXTRAPOLATE (2): how far a need seen is scaled up to bound a larger forward.
XTIER_CACHE_ELASTIC_BUF_WINDOW (300): the recent needs that room is kept for are only those learnt in the last
this many seconds of forwards; 0 keeps every one of them (the behaviour before time decay). Without it a long
session's forwards of small batches at long contexts (972 tokens at 89548: 1.0 GiB) accumulate in the window and
raise the 75th percentile for good, starving the extras (measured: free room fell from +0.84 to -0.21 GiB in 3 h).
XTIER_CACHE_ELASTIC_DEBUG=1: a log line for every need learnt and every prediction made while extra slots are held.
"""
import ctypes as C
import logging
import math
import os
import threading
import time

import torch

from xtier import config

logger = logging.getLogger(__name__)
GIB = 2 ** 30
RING_EVICTIONS = 2048   # evictions xtier_mailbox_pool_shrink posts at once: half the command ring (csrc/mailbox POOL_RING)
FORWARD = 'sglang.srt.model_executor.model_runner.ModelRunner.forward'
ON_IDLE = 'sglang.srt.managers.scheduler.Scheduler.on_idle'
_governor = None
_flush_when_idle = []   # a forward ran twice (_forward)


def enabled():
    return os.environ.get('XTIER_CACHE_ELASTIC', '0') == '1' and os.environ.get('XTIER_CACHE_ADAPT', '1') != '0'


def _env(name, default):
    value = os.environ.get(name, '')
    return float(value) if value.strip() else default


def layout(slots, experts):
    """(base, top) of a partly cached layer configured with `slots`: the slots mapped for good and the address space.
    XTIER_CACHE_ELASTIC_MAX (2.0, or XTIER_CACHE_ELASTIC_MAX_SLOTS) sets the top, XTIER_CACHE_ELASTIC_BASE (1.0) the
    base, both relative to `slots`: 2.0 / 1.0 adds slots in the prefill's memory to a layout; 1.0 / 0.1 keeps the
    layout's slots for decode but maps only a tenth for good, so that the launch can make more layers fully cached
    (they speed the prefill up) in the memory that frees. Without the elastic cache: (slots, slots)."""
    if not enabled() or slots <= 0 or slots >= experts:
        return slots, slots
    cap = os.environ.get('XTIER_CACHE_ELASTIC_MAX_SLOTS', '')
    top = int(cap) if cap.strip() else int(math.ceil(slots * _env('XTIER_CACHE_ELASTIC_MAX', 2.0)))
    top = max(1, min(experts, top))
    base = max(1, min(top, int(round(slots * _env('XTIER_CACHE_ELASTIC_BASE', 1.0)))))
    return base, top


class _Device:
    """__cuda_array_interface__ of reserved address space, for torch.as_tensor (no copy, not owned by torch)."""

    def __init__(self, ptr, shape):
        self.__cuda_array_interface__ = dict(shape=tuple(shape), typestr='|u1', data=(ptr, False), version=3)


_credit = [0]   # bytes the base slots given up so far leave unmapped (the elastic layers' plain bytes - mapped bytes)


def fit_base(lib, base, row_shapes):
    """The base of an elastic layer less the slots its arenas' granule rounding takes: the mapped base of every arena
    rounds up to a granule (2 MiB), so with the extra slots released the layers would hold up to four granules each
    more than plain slots; a model laid out to the last MiB (GLM-5.3: 0.6 GB free at its prefill peak) runs out of
    memory on that (10-26). A layer gives up a slot only when the credit the slots given up before leave cannot cover
    its rounding: the elastic layers so far never map more than their plain slots (GLM: one layer in three gives up
    a slot, MiniMax one in four, instead of every one)."""
    gran = lib.xtier_mailbox_vmm_granularity()
    if not gran:
        raise RuntimeError(lib.xtier_mailbox_error().decode())
    rows = [math.prod(r) for r in row_shapes]
    plain = base * sum(rows)
    b = base
    while b > 1 and sum(-(-b * r // gran) * gran for r in rows) - plain > _credit[0]:
        b -= 1
    _credit[0] -= sum(-(-b * r // gran) * gran for r in rows) - plain
    return b


def arena(lib, slots, row_shape, mapped, device):
    """uint8 [slots, *row_shape] over reserved device address space, the first `mapped` slots backed."""
    stride = math.prod(row_shape)
    va, gran = C.c_void_p(), C.c_size_t()
    if lib.xtier_mailbox_vmm_reserve(slots * stride, C.byref(va), C.byref(gran)) < 0:
        raise RuntimeError(lib.xtier_mailbox_error().decode())
    if lib.xtier_mailbox_vmm_map(va, 0, mapped * stride) < 0:
        raise RuntimeError(lib.xtier_mailbox_error().decode())
    t = torch.as_tensor(_Device(va.value, (slots,) + tuple(row_shape)), device=device)
    if t.data_ptr() != va.value:
        raise RuntimeError('xtier elastic cache: the arena tensor does not alias its address space')
    return t


def _check(lib, rc):
    if rc < 0:
        raise RuntimeError(lib.xtier_mailbox_error().decode())
    return rc


class Governor:
    """Sizes the extra slots of the elastic layers against the free device memory: `extra` slots over every layer's
    base (its planner / XTIER_CACHE_SLOTS count), at most its address space; all layers move together."""

    def __init__(self, pools, lib, commit):
        self.pools, self.lib, self.commit = pools, lib, commit
        self.device = pools[0].arena[0].device
        self.extra = 0
        self.cap = max(p.S - p.base for p in pools)
        self.last_room_log = 0.0   # XTIER_CACHE_ELASTIC_DEBUG: at most one growth-room line per 5 s
        self.row = [sum(a[0].numel() for a in p.arena) for p in pools]   # bytes of one slot per layer
        self.level = sum(self.row)   # bytes of one extra slot in every layer
        self.reserve = _env('XTIER_CACHE_ELASTIC_RESERVE_GIB', 2.0) * GIB
        self.critical = _env('XTIER_CACHE_ELASTIC_CRITICAL_GIB', 1.0) * GIB
        self.margin = _env('XTIER_CACHE_ELASTIC_MARGIN', 1.25)
        self.idle = int(_env('XTIER_CACHE_ELASTIC_IDLE', 32))
        self.idle_chunk = int(_env('XTIER_CACHE_ELASTIC_IDLE_CHUNK', 1024))
        self.chunking = False           # the last prefill forward of the target model filled its chunk: more follow
        self.every = max(1, int(_env('XTIER_CACHE_ELASTIC_CHECK', 16)))
        self.cooldown = _env('XTIER_CACHE_ELASTIC_COOLDOWN_S', 600.0)
        self.lock = threading.Lock()    # one resize at a time
        self.stop = threading.Event()   # asks a growth in progress to end
        self.grower = None
        self.since = 0                  # decode forwards since the last allocating one
        self.decodes = 0
        self.calm_until = 0.0
        self.off = False
        self.seen = {}                  # draft? -> {(tokens, context) rounded down: the largest need seen there}
        self.extrapolate = _env('XTIER_CACHE_ELASTIC_EXTRAPOLATE', 2.0)
        self.debug = os.environ.get('XTIER_CACHE_ELASTIC_DEBUG', '0') == '1'
        self.recent = []                # (time.monotonic(), need) of the last small allocating forwards
        self.buf_window = _env('XTIER_CACHE_ELASTIC_BUF_WINDOW', 300.0)   # 0: no time decay
        hm0 = max(config.hybrid_prefill_max(), config.gpu_prefill_min())
        self.small = int(_env('XTIER_CACHE_ELASTIC_SMALL', min(512, max(64, hm0 - 1)) if hm0 > 0 else 512))
        self.released = self.added = 0
        self.last_log = 0.0
        self.last_grow_check = 0.0    # grow_now's callers (the poller, on_idle) coalesce through this
        self.last_alloc = 0.0         # when an allocating forward last ran: the poller stays 10 s clear of it

    # --- sizes ---

    def predict(self, tokens, draft, ctx):
        """Bytes a forward of `tokens` tokens at a context of `ctx` tokens needs on top of what is in use (None: no
        need seen bounds it): the tightest bound from the needs seen, each scaled by how much larger this forward is
        in tokens and in context, if at most `extrapolate` times."""
        if ctx is None or tokens < 1:
            return None
        best = None
        hm = 0 if draft else max(config.hybrid_prefill_max(), config.gpu_prefill_min())
        for (t, c), n in self.seen.get(draft, {}).items():
            if hm > 0 and (t < hm <= tokens or t < 2048 <= tokens):   # staging regime changes at hm and 2048
                continue
            f = max(1.0, tokens / t) * max(1.0, ctx / c)
            if f <= self.extrapolate and (best is None or n * f < best):
                best = n * f
        return None if best is None else best * self.margin

    @staticmethod
    def _grid(x):
        """x rounded down to eighths of an octave."""
        return 2 ** (math.floor(8 * math.log2(x)) / 8)

    def learn(self, tokens, draft, need, ctx):
        """A forward's need, at its size and context rounded down to eighths of an octave (the largest need seen there;
        rounding down keeps every bound valid)."""
        if tokens <= self.small:
            self.recent = (self.recent + [(time.monotonic(), need)])[-32:]
        if self.debug:
            logger.info('xtier elastic cache: learnt %.2f GiB for %d tokens%s at %s', need / GIB, tokens,
                        ' (draft)' if draft else '', 'an unknown context' if ctx is None else f'a {ctx}-token context')
        if ctx is None or tokens < 1 or ctx < 1:
            return
        seen = self.seen.setdefault(draft, {})
        key = (self._grid(tokens), self._grid(ctx))
        seen[key] = max(need, seen.pop(key, 0))   # re-inserted: the most recent last
        if len(seen) > 1024:   # the oldest goes: a bound lost only makes the predictions more careful
            del seen[next(iter(seen))]

    def bytes(self, k0, k1):
        """Memory between k0 and k1 extra slots."""
        return sum(r * (min(k1, p.S - p.base) - min(k0, p.S - p.base)) for p, r in zip(self.pools, self.row))

    def _slots(self, p, k):
        return min(p.S, p.base + k)

    @staticmethod
    def free_bytes(empty=False):
        """Free device memory (after emptying the allocator's cache when `empty`)."""
        if empty:
            torch.cuda.empty_cache()
        return torch.cuda.mem_get_info()[0]

    # --- resizing ---

    def _stop_growth(self):
        g = self.grower
        if g is not None and g.is_alive():
            self.stop.set()
            g.join()
        self.stop.clear()

    def _settle(self):
        """Commit rounds until everything the policy posted is applied and its copies landed (the policy paused)."""
        lib = self.lib
        for _ in range(400):
            self.commit()
            torch.cuda.synchronize()
            if _check(lib, lib.xtier_mailbox_pool_quiesce(25)) == 0:
                return
        raise RuntimeError('xtier elastic cache: the expert policy did not settle')

    def release(self, target, why):
        """Down to `target` extra slots (at least 0) before the memory is needed; returns the slots released."""
        self._stop_growth()
        with self.lock:
            target = max(0, min(target, self.extra))
            if target >= self.extra:
                return 0
            lib = self.lib
            t0 = time.perf_counter()
            free0 = self.free_bytes()      # what the unmapped granules should show up as, in the line below
            _check(lib, lib.xtier_mailbox_pool_pause(1))
            try:
                self._settle()
                # The command ring takes RING_EVICTIONS evictions at once: the slots go in steps over every layer, each
                # applied before the next (2026-11-10 audit R6: 92 layers x 23 slots refused, nothing released).
                step = max(1, RING_EVICTIONS // max(1, len(self.pools)))
                k = self.extra
                while k > target:
                    k = max(target, k - step)
                    _check(lib, lib.xtier_mailbox_pool_shrink(k))
                    self._settle()           # the evictions leave the residency table before the granules go
                freed = self.bytes(target, self.extra)
                # cuMemUnmap invalidates the device VAs at once. _settle() above only drains the
                # kernels launched before it; the scheduler does not take the governor lock, so a
                # forward can still be submitted while the loop below unmaps. Drain both sides.
                torch.cuda.synchronize()
                for p in self.pools:
                    keep = self._slots(p, target)
                    for a in p.arena:
                        _check(lib, lib.xtier_mailbox_vmm_unmap(C.c_void_p(a.data_ptr()), keep * a[0].numel()))
                    p.active = keep
                torch.cuda.synchronize()
                n, self.extra = self.extra - target, target
            finally:
                lib.xtier_mailbox_pool_resume()
        self.released += 1
        self._log(f'released {n} extra slots per layer ({freed / GIB:.1f} GiB) for {why} in '
                  f'{(time.perf_counter() - t0) * 1e3:.0f} ms; free {free0 / GIB:.2f} -> '
                  f'{self.free_bytes() / GIB:.2f} GiB; +{self.extra} of +{self.cap} left')
        return n

    def _grow(self, target, step):
        """Background: map granules for more usable slots, `step` slots at a time while memory allows."""
        try:
            torch.cuda.set_device(self.device)
            self._grow_steps(target, step)
        except Exception as e:   # noqa: BLE001 - a failed growth turns the elastic cache off, serving goes on
            self.off = True
            logger.error('xtier elastic cache: growth failed (%s); elastic cache off for this process', e)

    def _grow_steps(self, target, step):
        lib = self.lib
        while not self.stop.is_set():
            with self.lock:
                old = self.extra
                new = min(target, old + step, self.fit(torch.cuda.mem_get_info()[0] - self.reserve - self.buffer()))
                if new <= old:
                    return
                try:
                    for p in self.pools:
                        a0, a1 = self._slots(p, old), self._slots(p, new)
                        for a in p.arena:
                            st = a[0].numel()
                            _check(lib, lib.xtier_mailbox_vmm_map(C.c_void_p(a.data_ptr()), a0 * st, (a1 - a0) * st))
                except RuntimeError as e:   # out of memory on the way: back to where it was, no growth for a while
                    for p in self.pools:
                        for a in p.arena:
                            lib.xtier_mailbox_vmm_unmap(C.c_void_p(a.data_ptr()), self._slots(p, old) * a[0].numel())
                    self.calm_until = time.monotonic() + self.cooldown
                    self._log(f'growth stopped at +{old} slots: {e}')
                    return
                _check(lib, lib.xtier_mailbox_pool_grow(new))
                for p in self.pools:
                    p.active = self._slots(p, new)
                self.extra = new
                self.added += 1
            if new >= target:
                self._log(f'+{self.extra} of +{self.cap} extra slots per layer usable '
                          f'({self.bytes(0, self.extra) / GIB:.1f} GiB)')
                return

    def _recent_values(self):
        """The needs in the window: those of the forwards up to `small` tokens learnt in the last `buf_window`
        seconds (every one of them when it is 0). Old ones go: a need seen hours ago is no forecast of the next
        small prefill, and keeping it only raises the percentile."""
        if self.buf_window > 0:
            cut = time.monotonic() - self.buf_window
            return [n for t, n in self.recent if t >= cut]
        return [n for _, n in self.recent]

    def buffer(self):
        """Room kept free for the usual small prefill when slots are added: the 75th percentile of the recent needs
        of the forwards up to `small` tokens, in the last `buf_window` seconds (XTIER_CACHE_ELASTIC_BUF_WINDOW)."""
        vals = self._recent_values()
        if len(vals) < 4:
            return 0
        return sorted(vals)[int(0.75 * (len(vals) - 1))] * self.margin

    def fit(self, room):
        """The most extra slots, from the current count up, whose memory fits in `room` bytes."""
        k = self.extra
        while k < self.cap and self.bytes(self.extra, k + 1) <= room:
            k += 1
        return k

    def keep(self, deficit):
        """The most extra slots, from the current count down, that free at least `deficit` bytes."""
        k = self.extra
        while k > 0 and self.bytes(k, self.extra) < deficit:
            k -= 1
        return k

    def emergency(self, why, disable=False):
        """Every extra slot back now; no growth for the cooldown (or ever)."""
        try:
            self.release(0, why)
        finally:
            self.calm_until = time.monotonic() + self.cooldown
            if disable:
                self.off = True
            logger.warning('xtier elastic cache: %s: extra slots released%s', why,
                           ', elastic cache off for this process' if disable else f', no growth for {self.cooldown:.0f} s')

    def _log(self, text, every=30.0):
        now = time.monotonic()
        if now - self.last_log >= every or 'stopped' in text or 'released' in text:
            self.last_log = now
            logger.info('xtier elastic cache: %s (%d releases, %d growth steps so far)', text, self.released,
                        self.added)

    # --- forward hooks ---

    def before_alloc(self, tokens, draft, ctx, full=False):
        """A forward that allocates: release what its predicted need and the reserve do not leave free. full: it
        fills its prefill chunk (the prompt goes on in another forward)."""
        self.since = 0
        self.last_alloc = time.monotonic()
        if not draft:
            self.chunking = full
        self._stop_growth()   # before the free memory is read
        if self.extra <= 0:
            return
        what = (f'a forward of {tokens} tokens{" (draft)" if draft else ""} at '
                f'{"an unknown context" if ctx is None else f"a {ctx}-token context"}')
        need = self.predict(tokens, draft, ctx)
        if self.debug:
            logger.info('xtier elastic cache: %s predicts %s, %.1f GiB free, +%d extra', what,
                        'nothing' if need is None else f'{need / GIB:.2f} GiB', self.free_bytes() / GIB, self.extra)
        if need is None:
            # No bound covers this forward: it is larger than every need seen, in tokens or in context, by more
            # than XTIER_CACHE_ELASTIC_EXTRAPOLATE. Releasing every extra slot here is safe but expensive: the
            # slots then take a whole grow to come back, so a session whose prompts keep changing size (every
            # chat turn, every bench scene) gives them up and takes them back all the time -- 2026-11-25, 0.1.10
            # + DSPARK: 427-token prompts released the 9 slots at each turn, hit 0.55 -> 0.47, 8% slower than
            # keeping them. The largest need learnt for a small forward is a better guess: it is what an average
            # prefill of this class costs, and `keep(deficit)` still releases every slot the forward would not
            # fit behind, so a genuinely larger one is handled exactly as before.
            vals = self._recent_values()
            if not vals:
                self.release(0, f'{what}, no need seen bounds it')
                return
            need = max(vals)
            if self.debug:
                logger.info('xtier elastic cache: %s has no bound; using the largest small need, %.2f GiB', what,
                            need / GIB)
        deficit = need + self.reserve - self.free_bytes()
        if deficit > 0:
            deficit = need + self.reserve - self.free_bytes(empty=True)
        # Hysteresis (2026-11-23): a release takes a whole slot, while a growth reads the free memory again
        # after emptying the allocator's cache, i.e. higher. A deficit under half a slot is a reading, not a
        # need: acting on it kicked a slot out that the next decode step put straight back, every 8 s.
        if deficit >= self.level * 0.5:
            self.release(self.keep(deficit), f'{what} (needs {need / GIB:.1f} GiB)')

    def after_decode(self):
        self.since += 1
        self.decodes += 1
        if self.decodes % self.every:
            return
        # What a prefill left in the allocator's cache is not in use: read again once that is emptied. A 128K prompt's
        # last chunk that needed 4 GiB more than predicted left 0.9 GiB free on the device, held by the cache alone
        # (2026-11-12, DeepSeek V4.1 with a 1M-token KV pool): every extra slot went back, none was added for the
        # cooldown, and decode was 10% slower for one request, 20% for four
        if self.extra > 0 and self.free_bytes() < self.critical and self.free_bytes(empty=True) < self.critical:
            self.emergency(f'free memory under {self.critical / GIB:.1f} GiB')
            return
        # not before a request's prefill has been seen: the decode-sized forwards of SGLang's start-up (CUDA graph
        # warm-ups, the adaptive speculation's captures) come before serving, and the captures need the memory
        # nor between the chunks of a long prompt (decode steps of another request, --prefill-decode-interval): the next
        # chunk would take the slots back
        idle = self.idle_chunk if self.chunking else self.idle
        if (self.off or not self.seen or self.since < idle or self.extra >= self.cap
                or time.monotonic() < self.calm_until or (self.grower is not None and self.grower.is_alive())):
            if self.debug and time.monotonic() - self.last_room_log >= 5.0:   # which gate is blocking growth
                self.last_room_log = time.monotonic()
                logger.info('xtier elastic cache: no growth: off=%s seen=%s since=%d of idle %d%s, extra %d of %d, '
                            'calm %.0f s left, grower %s', self.off,
                            {('draft' if k else 'target'): len(v) for k, v in self.seen.items()}, self.since, idle,
                            ' (chunking)' if self.chunking else '', self.extra, self.cap,
                            max(0.0, self.calm_until - time.monotonic()),
                            'running' if self.grower is not None and self.grower.is_alive() else 'idle')
            return
        from xtier.cache import pool
        if not pool.started():
            return
        try:
            from sglang.kernels.ops.attention.flash_attn.cute.interface import clear_shear_bias_workspace
            clear_shear_bias_workspace()   # release grow-only FA4 rel_bias prefill scratch (6-8 GiB on Inkling-2)
        except Exception:
            pass
        torch.cuda.empty_cache()   # what the last prefill left cached in the allocator
        free = torch.cuda.mem_get_info()[0]
        buf = self.buffer()
        room = free - self.reserve - buf
        target = self.fit(room)
        if self.debug and time.monotonic() - self.last_room_log >= 5.0:   # the room the fit saw, and its inputs
            self.last_room_log = time.monotonic()
            r = sorted(n for _, n in self.recent)
            # what the window left out: the buffer with every need kept, for a decay-off A/B from the same log
            allb = (sorted(r)[int(0.75 * (len(r) - 1))] * self.margin) if len(r) >= 4 else 0
            logger.info(
                'xtier elastic cache: room %.2f GiB = free %.2f - reserve %.2f - buffer %.2f '
                '(buffer = %d of %d recent in %gs, p75 %.2f GiB, no-decay would be %.2f GiB, recent [%s]); '
                'fit -> +%d (now +%d, cap +%d)',
                room / GIB, free / GIB, self.reserve / GIB, buf / GIB, len(self._recent_values()), len(r),
                self.buf_window, (buf / self.margin) / GIB if self.margin else 0, allb / GIB,
                ','.join('%.2f' % (x / GIB) for x in r), target, self.extra, self.cap)
        if target <= self.extra:
            return
        self.grower = threading.Thread(target=self._grow, args=(target, 2), name='xtier-elastic-grow', daemon=True)
        self.grower.start()

    def grow_now(self):
        """Add extra slots from an idle moment, without waiting for the decode counter.

        `after_decode` only sees a decode forward that enters ModelRunner.forward. With CUDA graphs the decode
        replays without entering it, so `self.since` stops at the capture's steps and the idle gate never opens:
        on 2026-11-25 (0.1.10, DSPARK=1, bs=1 graphs) `since` froze at 12 of 32 and, after a prefill had released
        the 9 extra slots at 18:41, +0 was added for 40 min -- hit 0.55 -> 0.49, general 42.8 -> 40.2. The empty
        allocator cache is what keeps `free` at 2.7 GiB after that: `after_decode` empties it right before it
        reads `free`, so with the gate shut the released memory never shows up as free either.

        An idle scheduler is the safest moment to grow: no forward is running, so nothing takes a slot straight
        back (the property XTIER_CACHE_ELASTIC_IDLE buys with its 32 decode steps)."""
        now = time.monotonic()
        if now - self.last_grow_check < 2.0:   # called from a 5 s poller and from on_idle: coalesce them
            return
        self.last_grow_check = now
        if self.off or not self.seen or self.extra >= self.cap:
            return
        if now < self.calm_until or (self.grower is not None and self.grower.is_alive()):
            return
        from xtier.cache import pool
        if not pool.started():
            return
        try:
            from sglang.kernels.ops.attention.flash_attn.cute.interface import clear_shear_bias_workspace
            clear_shear_bias_workspace()
        except Exception:   # noqa: BLE001 - not every model has that workspace
            pass
        torch.cuda.empty_cache()   # what the last prefill left cached in the allocator is not in use
        free = torch.cuda.mem_get_info()[0]
        buf = self.buffer()
        room = free - self.reserve - buf
        target = self.fit(room)
        if self.debug:
            logger.info('xtier elastic cache: idle grow check: room %.2f GiB = free %.2f - reserve %.2f - buffer '
                        '%.2f; fit -> +%d (now +%d, cap +%d)', room / GIB, free / GIB, self.reserve / GIB,
                        buf / GIB, target, self.extra, self.cap)
        if target <= self.extra:
            return
        self.grower = threading.Thread(target=self._grow, args=(target, 2), name='xtier-elastic-grow', daemon=True)
        self.grower.start()


def is_chunking() -> bool:
    return _governor is not None and _governor.chunking


def register(pools, lib, commit):
    """The elastic layers, once attached to the adaptive policy (cache/pool.py fill_all)."""
    global _governor
    _governor = Governor(pools, lib, commit)
    g = _governor
    bases = sorted({p.base for p in pools})
    tot_base = sum(p.base for p in pools)
    tot_full = sum(min(p.S, p.base + g.cap) for p in pools)
    logger.info('xtier elastic cache: %d layers, %s slots mapped, up to %d extra (%.2f GiB per extra slot in every '
                'layer); total base %d slots, total full %d slots; reserve %.1f GiB, critical %.1f GiB, margin %.2f',
                len(pools), bases[0] if len(bases) == 1 else f'{bases[0]}..{bases[-1]}', g.cap, g.level / GIB,
                tot_base, tot_full, g.reserve / GIB, g.critical / GIB, g.margin)
    # A poller, because nothing else is left to try: the decode forwards of a CUDA-graphed run replay without
    # entering ModelRunner.forward (2026-11-25: `since` froze at 12 of 32 with DSPARK + bs=1 graphs, so the 9 slips
    # a prefill had released never came back), and on_idle is only called when SGLang's event loop finds nothing to
    # do (a server under load may never). 5 s of latency buys nothing here: slots are worth ~0.3 GiB each and a
    # grow they call for costs nothing when nothing changed (grow_now is a no-op).
    def _poll():
        while not g.off:
            time.sleep(5.0)
            try:
                if time.monotonic() - g.last_alloc < 10.0:   # a prefill just ran: another may follow any moment
                    continue
                g.grow_now()
            except Exception:   # noqa: BLE001 - a periodic check must never take the server down
                logger.exception('xtier elastic cache: growth check failed')
    threading.Thread(target=_poll, name='xtier-elastic-poll', daemon=True).start()


def _decode_like(forward_batch):
    mode = forward_batch.forward_mode
    return mode.is_decode_or_idle() or mode.is_target_verify()


def _context(forward_batch):
    """The tokens the batch's requests hold, from the host-side lengths (None: not there)."""
    n = getattr(forward_batch, 'seq_lens_sum', None)
    if n is None:
        cpu = getattr(forward_batch, 'seq_lens_cpu', None)
        n = None if cpu is None else int(cpu.sum())
    return None if n is None else int(n)


def _fills_chunk(runner, tokens):
    """A prefill forward at the chunk size (--chunked-prefill-size; within a sixteenth: chunks end on page
    boundaries): the scheduler cut a prompt there, its next chunk follows."""
    chunk = getattr(getattr(runner, 'server_args', None), 'chunked_prefill_size', None) or 0
    return chunk > 0 and tokens * 16 >= chunk * 15


def _oom(e):
    return isinstance(e, torch.OutOfMemoryError) or (isinstance(e, RuntimeError) and 'out of memory' in str(e))


def _guarded(g, fn, *args):
    """A governor step that must never fail the forward: an error turns the elastic cache off (slots stay as they are,
    the policy runs on)."""
    try:
        fn(*args)
    except Exception as e:   # noqa: BLE001
        g.off = True
        try:
            g.lib.xtier_mailbox_pool_resume()
        except Exception:   # noqa: BLE001
            pass
        logger.error('xtier elastic cache: %s failed (%s); elastic cache off for this process', fn.__name__, e)


def _forward(original, runner, forward_batch, *args, **kwargs):
    """Around SGLang's ModelRunner.forward: resize the extra slots around the forwards that allocate."""
    g = _governor
    if g is None or g.off or torch.cuda.is_current_stream_capturing():
        return original(runner, forward_batch, *args, **kwargs)
    if _decode_like(forward_batch):
        out = original(runner, forward_batch, *args, **kwargs)
        _guarded(g, g.after_decode)
        return out
    ids = getattr(forward_batch, 'input_ids', None)
    tokens = int(ids.shape[0]) if ids is not None and ids.dim() > 0 else 0
    draft = bool(getattr(runner, 'is_draft_worker', False))
    ctx = _context(forward_batch)
    _guarded(g, g.before_alloc, tokens, draft, ctx, _fills_chunk(runner, tokens))
    torch.cuda.reset_peak_memory_stats()
    before, held = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
    retry = False
    try:
        out = original(runner, forward_batch, *args, **kwargs)
    except Exception as e:   # noqa: BLE001 - only out of memory with extra slots held is handled
        if not _oom(e) or g.extra <= 0:
            raise
        retry = True
    if retry:   # out of the except block: the failed attempt's frames and their tensors are released by now
        _guarded(g, g.emergency, f'out of memory in a forward of {tokens} tokens', True)
        g.off = True
        torch.cuda.empty_cache()
        out = original(runner, forward_batch, *args, **kwargs)
        logger.error('xtier elastic cache: a forward of %d tokens ran twice: that request\'s results may be off, the '
                     'prefix cache is dropped once the server is idle', tokens)
        _flush_when_idle.append(True)
    g.learn(tokens, draft, max(0, torch.cuda.max_memory_allocated() - before, torch.cuda.max_memory_reserved() - held),
            ctx)
    return out


def _on_idle(original, scheduler, *args, **kwargs):
    idle = scheduler.is_fully_idle()
    if _flush_when_idle and idle:
        _flush_when_idle.clear()
        scheduler.flush_cache()
    # The decode forwards of a CUDA-graphed run replay without entering ModelRunner.forward, so after_decode never
    # counts a decode step and its growth gate never opens: add the extra slots from an idle moment instead.
    g = _governor
    if g is not None and idle:
        _guarded(g, g.grow_now)
    return original(scheduler, *args, **kwargs)


def install(registry, hook_type):
    """Scheduler processes: the forward hook (the governor appears once the elastic layers are attached)."""
    if not enabled():
        return False
    registry.register(FORWARD, _forward, hook_type.AROUND)
    registry.register(ON_IDLE, _on_idle, hook_type.AROUND)
    return True
