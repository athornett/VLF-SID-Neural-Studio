# SPDX-License-Identifier: AGPL-3.0-only
# Part of RadioScope - Copyright (C) 2026 Andrew Thornett. GNU AGPL-3.0: see LICENSE.txt and LICENSING.txt.
"""RadioScope stream engine: a small, numpy-based replacement for the GNU Radio
scheduler.

Blocks exchange numpy arrays through per-input buffers. Hardware sources
(SDR, sound card, files) run in their own threads and hand chunks to the
engine; everything else runs on one DSP thread in topological order.
Sources that only exist to feed a partner (null source, signal source,
repeating vector source) are generated on demand, as much as the partner
needs, which mirrors how GNU Radio paces them."""
import threading
import time
import queue
import traceback
import numpy as np

DTYPES = {'complex': np.complex64, 'fc32': np.complex64, 'float': np.float32, 'f32': np.float32,
          'int': np.int32, 'short': np.int16, 'byte': np.int8, 'bool': np.int8}

MAX_ITEMS = 1 << 18          # largest chunk handed to a block at once (scalar items)
BUF_CAP_ITEMS = 1 << 22      # scalar items kept per input before dropping oldest (V6.1: was 1 << 23; about
                             # 1.75 s at 2.4 MS/s, so data is never more than that late when the PC cannot keep up)
SOURCE_QUEUE_CAP_ITEMS = 1 << 23   # 1420MHz Drift Scan Studio V3.2 (audit F19): scalar items waiting from paced
                                   # sources (about 3.5 s at 2.4 MS/s); beyond it NEW chunks are dropped and counted
MAX_DRAIN_ITEMS = 1 << 21          # V3.2: at most this many items moved from the sources per scheduler cycle, so a
                                   # fast source cannot starve the processing blocks


def dtype_of(t):
    return np.dtype(DTYPES.get(str(t), np.float32))


class Buffer(object):
    __slots__ = ('chunks', 'count', 'vlen', 'dtype', 'cap', 'dropped', 'dropped_items', 'total_dropped',
                 'total_dropped_items')

    def __init__(self, dtype, vlen):
        self.chunks = []
        self.count = 0
        self.vlen = max(1, int(vlen))
        self.dtype = dtype
        self.cap = max(64, BUF_CAP_ITEMS // self.vlen)
        self.dropped = 0
        self.dropped_items = 0      # V8.4: how many items were dropped, not only how often
        self.total_dropped = 0      # V3.2: since start, for the loss record
        self.total_dropped_items = 0

    def append(self, a):
        n = len(a)
        if not n:
            return
        self.chunks.append(a)
        self.count += n
        if self.count > self.cap:
            k = self.count - self.cap
            self.consume(k)
            self.dropped += 1
            self.dropped_items += k
            self.total_dropped += 1
            self.total_dropped_items += k

    def peek(self, maxn):
        if not self.chunks:
            return None
        if len(self.chunks) > 1 and len(self.chunks[0]) < maxn:
            self.chunks = [np.concatenate(self.chunks)]
        a = self.chunks[0]
        return a[:maxn]

    def consume(self, n):
        n = int(n)
        if n <= 0:
            return
        self.count -= n
        while n > 0 and self.chunks:
            a = self.chunks[0]
            if len(a) <= n:
                n -= len(a)
                self.chunks.pop(0)
            else:
                self.chunks[0] = a[n:]
                n = 0
        if self.count < 0:
            self.count = 0

    def clear(self):
        self.chunks = []
        self.count = 0


class Block(object):
    """Base class for engine blocks.

    in_ports / out_ports: lists of (dtype, vlen). work(ins) receives one array
    (or None when empty) per input and returns (consumed, outputs)."""
    paced = False         # produces data from its own thread (hardware / file)
    need = 1              # minimum items per call on each input
    lazy = False          # generated on demand for its consumers
    one_shot = False      # emits once at start (non-repeating vector source)

    def __init__(self, engine, name, params):
        self.engine = engine
        self.name = name
        self.p = dict(params)
        self.in_ports = []
        self.out_ports = []
        self.msg_handlers = {}
        self.error_reported = False

    # -- param updates from variable callbacks
    def update(self, key, value):
        self.p[key] = value
        self.on_update(key, value)

    def on_update(self, key, value):
        pass

    # -- lifecycle
    def start(self):
        pass

    def stop(self):
        pass

    # -- data
    def work(self, ins):
        raise NotImplementedError

    def lazy_want(self, port, ins):
        """How many items to generate for a lazily fed input port."""
        n = 0
        for i, a in enumerate(ins):
            if i != port and a is not None:
                n = max(n, len(a))
        return n

    def generate(self, n):
        raise NotImplementedError

    def handle_msg(self, port, msg):
        fn = self.msg_handlers.get(port)
        if fn:
            fn(msg)

    def publish(self, port, msg):
        self.engine.publish(self, port, msg)

    def push(self, port, arr):
        """For paced sources: hand a chunk to the engine (thread safe). V3.2 (audit F19): the queue is bounded -
        a chunk that would take it past SOURCE_QUEUE_CAP_ITEMS is dropped and counted (loss policy: drop newest)."""
        self.engine.enqueue(self, port, arr)


def sync_n(ins):
    n = None
    for a in ins:
        if a is None:
            return 0
        n = len(a) if n is None else min(n, len(a))
    return n or 0


class Engine(object):
    def __init__(self, log=print):
        self.blocks = {}
        self.order = []
        self.edges = []
        self.msg_edges = []
        self.inbuf = {}
        self.out_edges = {}
        self.msg_out = {}
        self.lazy_feed = {}
        self.lock = threading.RLock()
        self.source_queue = queue.Queue()
        self.qlock = threading.Lock()
        self.queued_items = 0            # V3.2 (audit F19): items now waiting in source_queue
        self.max_queued_items = 0
        self.loss = {}                   # name -> [times, scalar items] lost since start()
        self.t_start = None
        self.wake = threading.Event()
        self.running = False
        self.thread = None
        self.log = log
        self.errors = {}
        self._last_drop_report = 0
        self.ui_error = lambda title, text: self.log('%s: %s' % (title, text))

    # ---------------------------------------------------------------- build
    def add(self, blk):
        self.blocks[blk.name] = blk

    def connect(self, src, sport, dst, dport):
        self.edges.append((src, int(sport), dst, int(dport)))

    def msg_connect(self, src, sport, dst, dport):
        self.msg_edges.append((src, str(sport), dst, str(dport)))

    def finalize(self):
        for (s, sp, d, dp) in self.edges:
            sb, db = self.blocks[s], self.blocks[d]
            dt, vlen = (db.in_ports[dp] if dp < len(db.in_ports) else
                        (sb.out_ports[sp] if sp < len(sb.out_ports) else (np.dtype(np.float32), 1)))
            key = (d, dp)
            if sb.lazy:
                self.lazy_feed[key] = sb
            else:
                self.inbuf.setdefault(key, Buffer(dt, vlen))
            self.out_edges.setdefault((s, sp), []).append(key)
        for (s, sp, d, dp) in self.msg_edges:
            self.msg_out.setdefault((s, sp), []).append((d, dp))
        # topological order of the stream graph
        indeg = {n: 0 for n in self.blocks}
        succ = {n: set() for n in self.blocks}
        for (s, sp, d, dp) in self.edges:
            if d not in succ[s]:
                succ[s].add(d)
                indeg[d] += 1
        order = [n for n in self.blocks if indeg[n] == 0]
        i = 0
        while i < len(order):
            for m in succ[order[i]]:
                indeg[m] -= 1
                if indeg[m] == 0:
                    order.append(m)
            i += 1
        rest = [n for n in self.blocks if n not in order]   # cycles (not expected)
        self.order = [self.blocks[n] for n in order + rest
                      if not self.blocks[n].paced and not self.blocks[n].lazy
                      and self.blocks[n].in_ports]
        for (d, dp), buf in self.inbuf.items():
            need = int(getattr(self.blocks[d], 'need', 1) or 1)
            buf.cap = max(buf.cap, 4 * need)

    # ---------------------------------------------------------------- data flow
    def _push_out(self, name, port, arr):
        for key in self.out_edges.get((name, port), ()):
            buf = self.inbuf.get(key)
            if buf is not None:
                buf.append(arr)

    def publish(self, src_blk, port, msg):
        for (d, dp) in self.msg_out.get((src_blk.name, str(port)), ()):
            try:
                self.blocks[d].handle_msg(dp, msg)
            except Exception as e:
                self._report(self.blocks[d], e)

    def _report(self, blk, e):
        if not blk.error_reported:
            blk.error_reported = True
            self.log('RadioScope: block %s error: %s' % (blk.name, e))
            traceback.print_exc()

    def enqueue(self, blk, port, arr):
        n = int(getattr(arr, 'size', len(arr)))
        with self.qlock:
            if self.queued_items + n > SOURCE_QUEUE_CAP_ITEMS:
                rec = self.loss.setdefault(blk.name + ' (source queue full)', [0, 0])
                rec[0] += 1
                rec[1] += n
                return False
            self.queued_items += n
            self.max_queued_items = max(self.max_queued_items, self.queued_items)
        self.source_queue.put((blk, port, arr, n))
        self.wake.set()
        return True

    def _drain_sources(self):
        moved = 0
        while moved < MAX_DRAIN_ITEMS:
            try:
                blk, port, arr, n = self.source_queue.get_nowait()
            except queue.Empty:
                break
            with self.qlock:
                self.queued_items -= n
            self._push_out(blk.name, port, arr)
            moved += n
        return moved > 0

    def loss_totals(self):
        """V3.2 (audit F19): samples lost since start() - source queue full and inputs that could not keep up."""
        out = dict((k, list(v)) for k, v in self.loss.items())
        for key, buf in self.inbuf.items():
            t = getattr(buf, 'total_dropped_items', 0)
            if t:
                out['%s input %d (could not keep up)' % key] = [getattr(buf, 'total_dropped', 0), t * buf.vlen]
        return out

    def write_loss_record(self, folder):
        """Appends this run's losses to <folder>/ezRA_data_loss_log.csv (UTC start, stop, input, times, samples)."""
        import os
        import datetime as _d
        try:
            p = os.path.join(folder, 'ezRA_data_loss_log.csv')
            new = not os.path.exists(p)
            t0 = _d.datetime.utcfromtimestamp(self.t_start or time.time()).strftime('%Y-%m-%dT%H:%M:%SZ')
            t1 = _d.datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%SZ')
            tot = self.loss_totals()
            with open(p, 'a') as fh:
                if new:
                    fh.write('start_utc,stop_utc,input,times,samples_lost\n')
                if not tot:
                    fh.write('%s,%s,all,0,0\n' % (t0, t1))
                for k, (n, items) in sorted(tot.items()):
                    fh.write('%s,%s,"%s",%d,%d\n' % (t0, t1, k.replace('"', "'"), n, items))
            return p
        except Exception as ex:
            self.log('Could not write the data-loss record: %s' % ex)

    def _run_block(self, b):
        nin = len(b.in_ports)
        ins = []
        keys = []
        for i in range(nin):
            key = (b.name, i)
            keys.append(key)
            buf = self.inbuf.get(key)
            if buf is None:
                ins.append(None)
            else:
                vlen = buf.vlen
                need = int(getattr(b, 'need', 1) or 1)
                if buf.count < need:
                    ins.append(None)
                else:
                    ins.append(buf.peek(max(need, MAX_ITEMS // vlen)))
        # top up lazily generated inputs
        for i, key in enumerate(keys):
            src = self.lazy_feed.get(key)
            if src is not None:
                want = b.lazy_want(i, ins)
                ins[i] = src.generate(int(want)) if want > 0 else None
        if nin and all(a is None or len(a) == 0 for a in ins) and not getattr(b, 'always_run', False):
            return False
        try:
            consumed, outs = b.work(ins)
        except Exception as e:
            self._report(b, e)
            # drop the input so a broken block does not stall its neighbours
            consumed = [len(a) if a is not None else 0 for a in ins]
            outs = []
        prog = False
        for i, key in enumerate(keys):
            c = consumed[i] if i < len(consumed) else 0
            if c:
                prog = True
                buf = self.inbuf.get(key)
                if buf is not None:
                    buf.consume(c)
        for port, arr in enumerate(outs or ()):
            if arr is not None and len(arr):
                prog = True
                self._push_out(b.name, port, arr)
        return prog

    def _loop(self):
        while self.running:
            moved = self._drain_sources()
            busy = False
            for b in self.order:
                for _ in range(8):
                    with self.lock:
                        ran = self._run_block(b)
                    if not ran:
                        break
                    busy = True
            now = time.time()
            if now - self._last_drop_report > 30:
                self._report_drops()
            if not moved and not busy:
                self.wake.wait(0.01)
                self.wake.clear()

    def start(self):
        # V7.7: a processing thread from an earlier run that has still not ended means no new run (two threads
        # would process the same buffers); buffers are emptied, so no samples from before the stop are processed
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(10.0)
            if self.thread.is_alive():
                self.log('RadioScope: the previous processing run has not ended - not started again')
                return False
        self.thread = None
        while True:                              # V8.4: chunks a receiver queued before the stop are not used
            try:
                self.source_queue.get_nowait()
            except queue.Empty:
                break
        with self.qlock:
            self.queued_items = 0
            self.max_queued_items = 0
            self.loss = {}
        self.t_start = time.time()
        for buf in self.inbuf.values():
            buf.chunks = []
            buf.count = 0
            buf.dropped = 0
            buf.dropped_items = 0
            buf.total_dropped = 0
            buf.total_dropped_items = 0
        self._last_drop_report = time.time()
        for b in self.blocks.values():
            if b.one_shot:
                try:
                    for port, arr in enumerate(b.generate_once()):
                        self._push_out(b.name, port, arr)
                except Exception as e:
                    self._report(b, e)
        self.running = True
        self.thread = threading.Thread(target=self._loop, name='RA-Suite-DSP', daemon=True)
        self.thread.start()
        for b in self.blocks.values():
            try:
                b.start()
            except Exception as e:
                self._report(b, e)

    def _report_drops(self):
        self._last_drop_report = time.time()
        for name, (n, items) in list(self.loss.items()):
            self.log('1420MHz Drift Scan Studio: %s - could not keep up, %d chunks, %d samples lost so far' % (name, n, items))
        for key, buf in list(self.inbuf.items()):
            if buf.dropped:
                self.log('RadioScope: %s input %d could not keep up (data dropped %d times, %d samples lost)'
                         % (key[0], key[1], buf.dropped, buf.dropped_items * buf.vlen))
                buf.dropped = 0
                buf.dropped_items = 0

    def stop(self):
        if not self.running and self.thread is None:
            return
        self.running = False
        self.wake.set()
        if self.thread:
            self.thread.join(3.0)
            if self.thread.is_alive():          # V5.6: keep the reference; start() waits for it
                self.log('RadioScope: the processing thread is slow to stop')
            else:
                self.thread = None
        with self.lock:
            for b in self.blocks.values():
                try:
                    b.stop()
                except Exception:
                    pass
            self._report_drops()                 # V7.7: drops since the last 30 s report are not lost

    def step(self, rounds=1):
        """Run the scheduler synchronously (used by the self-test)."""
        for _ in range(rounds):
            self._drain_sources()
            with self.lock:
                for b in self.order:
                    for _ in range(8):
                        if not self._run_block(b):
                            break
