# SPDX-License-Identifier: AGPL-3.0-only
# VLF SID Neural Studio - download the GOES X-ray files for an offline bundle (used by Make_Offline_Bundle).
# Usage: python vlf_bundle_goes.py <folder> <years, e.g. 2012-2016,2023-2026>
import os
import sys
import importlib.util
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
GRC = os.path.join(os.path.dirname(HERE), 'VLF_SID_Neural_Studio_V1.5.grc')


def years(spec):
    out = set()
    for part in spec.replace(' ', '').split(','):
        if '-' in part:
            a, b = part.split('-')
            out |= set(range(int(a), int(b) + 1))
        elif part:
            out.add(int(part))
    return sorted(out)


def main():
    folder, spec = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else '2010-2026'
    d = yaml.safe_load(open(GRC, encoding='utf-8'))
    code = [b for b in d['blocks'] if b['name'] == 'vs_core'][0]['parameters']['source_code']
    core = importlib.util.module_from_spec(importlib.util.spec_from_loader('vs_core_bundle', loader=None))
    exec(compile(code, 'vs_core', 'exec'), core.__dict__)
    ys = years(spec)
    urls = core.goes_urls(ys) + core.flsum_urls()
    print('  %d GOES files for %s' % (len(urls), spec), flush=True)
    got = core.download(urls, folder, lambda i, n, s: print('   %d/%d %s' % (i + 1, n, s), flush=True) if s else None)
    print('  %d files in %s' % (len(got), folder))
    return 0 if got else 1


if __name__ == '__main__':
    sys.exit(main())
