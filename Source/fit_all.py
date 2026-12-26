# LRO VLF SID analysis - fit every channel, at the flares and at the fake times, in parts that run side by side  V1.4_251226
# Usage: python fit_all.py [number of processes]     (screen_all.py first; then calibrate.py).  Channels do not depend on each other.
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from common import OUT
from series import list_channels

def part(job):
    ch, null = job; os.environ["VLF_TAG"] = "_part_" + ch; import response; r = response.run([ch], null=null); return ch, null, len(r)

if __name__ == "__main__":
    C = list(list_channels()); big = sorted(C, key=lambda c: -os.path.getsize(list_channels()[c]))
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 3) as ex:
        for ch, null, n in ex.map(part, [(c, z) for c in big for z in (False, True)]): print("%s%s: %d fits" % (ch, " (fake times)" if null else "", n), flush=True)
    for nm in ("flare_responses", "flare_responses_null"):
        rows = []
        for ch in C: p = os.path.join(OUT, "%s_part_%s.json" % (nm, ch)); rows += json.load(open(p)); os.remove(p)
        json.dump(rows, open(os.path.join(OUT, nm + ".json"), "w")); print(nm, len(rows), "fits")
