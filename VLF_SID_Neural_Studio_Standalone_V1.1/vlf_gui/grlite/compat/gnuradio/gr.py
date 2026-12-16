# SPDX-License-Identifier: AGPL-3.0-only
# Part of RadioScope - Copyright (C) 2026 Andrew Thornett. GNU AGPL-3.0: see LICENSE.txt and LICENSING.txt.
"""Stand-in for gnuradio.gr: the block base classes used by embedded Python blocks.

The RadioScope runtime (grlite.engine) drives these blocks: it calls work() /
general_work() with numpy arrays exactly as GNU Radio does, and routes
message ports."""
import numpy as np

WORK_DONE = -1
WORK_CALLED_PRODUCE = -2
sizeof_gr_complex = 8
sizeof_float = 4
sizeof_int = 4
sizeof_short = 2
sizeof_char = 1


def _norm_sig(sig):
    out = []
    for s in (sig or []):
        if isinstance(s, tuple):
            dt, vlen = s[0], int(s[1])
        else:
            dt, vlen = s, 1
        out.append((np.dtype(dt), vlen))
    return out


class tag_t(object):
    def __init__(self):
        self.offset = 0
        self.key = None
        self.value = None
        self.srcid = None


class basic_block(object):
    def __init__(self, name='', in_sig=None, out_sig=None):
        self._grl_name = name
        self._grl_in = _norm_sig(in_sig)
        self._grl_out = _norm_sig(out_sig)
        self._grl_msg_in = []
        self._grl_msg_out = []
        self._grl_handlers = {}
        self._grl_written = [0] * len(self._grl_out)
        self._grl_read = [0] * len(self._grl_in)
        self._grl_consumed = [0] * len(self._grl_in)
        self._grl_produced = [0] * len(self._grl_out)
        self._grl_pub = None          # set by the engine: fn(port_name, msg)
        self._grl_output_multiple = 1

    # ---- identity
    def name(self):
        return self._grl_name

    def alias(self):
        return self._grl_name

    def unique_id(self):
        return id(self)

    def symbol_name(self):
        return self._grl_name

    # ---- message ports
    def message_port_register_in(self, port):
        self._grl_msg_in.append(_pname(port))

    def message_port_register_out(self, port):
        self._grl_msg_out.append(_pname(port))

    def set_msg_handler(self, port, fn):
        self._grl_handlers[_pname(port)] = fn

    def message_port_pub(self, port, msg):
        if self._grl_pub is not None:
            self._grl_pub(_pname(port), msg)

    # ---- stream bookkeeping
    def nitems_written(self, i):
        return self._grl_written[i]

    def nitems_read(self, i):
        return self._grl_read[i]

    def consume(self, i, n):
        self._grl_consumed[i] += int(n)

    def consume_each(self, n):
        for i in range(len(self._grl_consumed)):
            self._grl_consumed[i] += int(n)

    def produce(self, i, n):
        self._grl_produced[i] += int(n)

    def add_item_tag(self, *a, **k):
        pass

    def get_tags_in_range(self, *a, **k):
        return []

    def get_tags_in_window(self, *a, **k):
        return []

    def set_tag_propagation_policy(self, *a):
        pass

    def set_relative_rate(self, *a):
        pass

    def set_output_multiple(self, n):
        self._grl_output_multiple = max(1, int(n))

    def output_multiple(self):
        return self._grl_output_multiple

    def set_history(self, n):
        pass

    def history(self):
        return 1

    def set_min_noutput_items(self, n):
        pass

    def set_max_noutput_items(self, n):
        pass

    def start(self):
        return True

    def stop(self):
        return True

    def forecast(self, noutput_items, ninputs):
        return [noutput_items] * ninputs


class sync_block(basic_block):
    pass


class decim_block(basic_block):
    def __init__(self, name='', in_sig=None, out_sig=None, decim=1):
        basic_block.__init__(self, name, in_sig, out_sig)
        self._grl_decim = max(1, int(decim))

    def decimation(self):
        return self._grl_decim

    def set_decimation(self, d):
        self._grl_decim = max(1, int(d))


class interp_block(basic_block):
    def __init__(self, name='', in_sig=None, out_sig=None, interp=1):
        basic_block.__init__(self, name, in_sig, out_sig)
        self._grl_interp = max(1, int(interp))


class hier_block2(object):
    def __init__(self, *a, **k):
        raise NotImplementedError('hierarchical blocks are not supported by RadioScope')


class top_block(object):
    def __init__(self, *a, **k):
        pass


def io_signature(*a, **k):
    return None


def _pname(port):
    try:
        import pmt
        if isinstance(port, pmt.Symbol):
            return port.name
    except Exception:
        pass
    return str(port)


class logger(object):
    def __init__(self, name=''):
        self.name = name

    def info(self, *a):
        print(self.name, *a)

    warn = warning = error = debug = info
