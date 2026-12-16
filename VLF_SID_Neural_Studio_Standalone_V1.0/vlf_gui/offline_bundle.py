# SPDX-License-Identifier: AGPL-3.0-only
# Part of VLF SID Neural Studio (tools from RadioScope / 1420MHz Galaxy Studio) - Copyright (C) 2026 Andrew Thornett. GNU AGPL-3.0: see LICENSE.txt.
"""RadioScope V8.9: helper for Make_Offline_Bundle (Windows .bat and Linux/macOS .sh).

    python offline_bundle.py finish <bundle folder> <prefix> <pkgs folder> [<pkgs folder> ...]
    python offline_bundle.py zip <Standalone folder> <Windows|Linux|macOS>        (VLF SID Neural Studio V2.6)
    python offline_bundle.py verify <bundle folder>                               (V3.2: hash check before installing)

Run with the Python of the temporary Miniforge the bundle maker installed (<prefix>), after it has installed
everything. It
  1. copies every package archive (.conda / .tar.bz2) the installation used into <bundle>/pkgs, so that
     the bundle holds all of them;
  2. copies each package's licence files into <bundle>/licences/<package>/;
  3. writes <bundle>/packages_licences.csv (name, version, build, licence, file, source) and
     <bundle>/SOURCES_AND_LICENCES.txt (what the bundle contains, its licences and where the source of each
     package is, with the offer of source that the GPL and LGPL ask for);
  4. removes the unpacked package folders from <bundle>/pkgs, keeping only the archives.
"""
import csv
import glob
import json
import os
import shutil
import sys
import datetime

NOTICE = """VLF SID Neural Studio offline bundle - contents, licences and source code
================================================================

Made {when} by Make_Offline_Bundle for VLF SID Neural Studio Standalone {version}
on {plat}. {n} conda packages and {w} Python wheels.

This folder holds copies of free and open-source software made by other people, so that
VLF SID Neural Studio Standalone can be installed without an internet connection:

  Miniforge3 installer   Miniforge (conda-forge), BSD-3-Clause licence.
  pkgs/                  the conda-forge packages the installer installs, unchanged, as
                         downloaded from https://conda.anaconda.org/conda-forge. Each archive
                         also contains its own licence (info/licenses) and its recipe (info/).
  wheels/                Python wheels from https://pypi.org (PyTorch CPU from https://download.pytorch.org/whl/cpu and its dependencies), unchanged.
  licences/              the licence files of every package, copied out of the archives.
  packages_licences.csv  every package: name, version, build, licence, file and where its
                         source code is.
  packages_explicit.txt  the exact list the installer installs (conda "explicit" format).

None of these packages is part of VLF SID Neural Studio, and none was changed. Each one keeps its own
licence; VLF SID Neural Studio's own licence (GNU AGPL-3.0) is in LICENSE.txt and LICENSING.txt.
The GOES X-ray files (../GOES) are NOAA data (public domain).

Source code
-----------
Most packages have permissive licences (BSD, MIT, Apache, PSF, ...). Some have the GNU GPL or
LGPL (for example PyQt5, Qt, libusb and several receiver libraries; see the "licence" column
of packages_licences.csv). For every package:

  - the conda-forge recipe, with the address of the exact upstream source it was built from,
    is at https://github.com/conda-forge/<name>-feedstock (the "source" column), and inside
    the package archive in info/recipe;
  - the upstream source archive is the one named in that recipe.

Written offer: for at least three years after this bundle was given to you, whoever gave it
to you will, on request and for no more than the cost of making and sending a copy, provide
the complete corresponding source code of any GPL- or LGPL-licensed package in it. For bundles
made and given out by Andrew Thornett, ask him (contact details in LICENSING.txt).
"""


def main():
    if len(sys.argv) < 5 or sys.argv[1] != 'finish':
        print(__doc__)
        return 2
    bundle, prefix, pkg_dirs = sys.argv[2], sys.argv[3], sys.argv[4:]
    out_pkgs = os.path.join(bundle, 'pkgs')
    lic_root = os.path.join(bundle, 'licences')
    os.makedirs(out_pkgs, exist_ok=True)
    os.makedirs(lic_root, exist_ok=True)
    version = '?'
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        for line in open(os.path.join(here, 'ezra_gui.py'), encoding='utf-8'):
            if line.startswith('VERSION = '):
                version = line.split('=', 1)[1].strip().strip("'\"")
                break
    except OSError:
        pass

    rows = []
    missing = []
    for meta in sorted(glob.glob(os.path.join(prefix, 'conda-meta', '*.json'))):
        try:
            m = json.load(open(meta, encoding='utf-8'))
        except (OSError, ValueError):
            continue
        name, ver, build = m.get('name', ''), m.get('version', ''), m.get('build', '')
        fn = m.get('fn') or ''
        stem = fn[:-6] if fn.endswith('.conda') else (fn[:-8] if fn.endswith('.tar.bz2') else fn)
        # 1. the archive into the bundle
        have = os.path.exists(os.path.join(out_pkgs, fn)) if fn else False
        if not have:
            for d in pkg_dirs:
                src = os.path.join(d, fn)
                if fn and os.path.exists(src):
                    shutil.copy2(src, os.path.join(out_pkgs, fn))
                    have = True
                    break
        if not have:
            missing.append(fn or name)
        # 2. licence files (from an unpacked package folder, wherever it is)
        for d in [out_pkgs] + pkg_dirs:
            ld = os.path.join(d, stem, 'info', 'licenses')
            if stem and os.path.isdir(ld):
                dst = os.path.join(lic_root, name)
                if os.path.isdir(dst):
                    shutil.rmtree(dst)
                shutil.copytree(ld, dst)
                break
        rows.append({'name': name, 'version': ver, 'build': build, 'licence': m.get('license', ''),
                     'file': fn, 'source': 'https://github.com/conda-forge/%s-feedstock' % name})

    wheels = sorted(os.path.basename(p) for p in glob.glob(os.path.join(bundle, 'wheels', '*')))
    for w in wheels:
        rows.append({'name': w.split('-')[0], 'version': w.split('-')[1] if '-' in w else '', 'build': 'wheel',
                     'licence': 'see https://pypi.org/project/%s/' % w.split('-')[0], 'file': 'wheels/' + w,
                     'source': 'https://pypi.org/project/%s/#files' % w.split('-')[0]})
    with open(os.path.join(bundle, 'packages_licences.csv'), 'w', newline='', encoding='utf-8') as fh:
        wr = csv.DictWriter(fh, fieldnames=['name', 'version', 'build', 'licence', 'file', 'source'])
        wr.writeheader()
        wr.writerows(rows)

    with open(os.path.join(bundle, 'SOURCES_AND_LICENCES.txt'), 'w', encoding='utf-8') as fh:
        fh.write(NOTICE.format(when=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M UTC'), version=version,
                               plat=sys.platform, n=len(rows) - len(wheels), w=len(wheels)))

    # 4. keep only the archives in pkgs
    for p in os.listdir(out_pkgs):
        full = os.path.join(out_pkgs, p)
        if os.path.isdir(full):
            shutil.rmtree(full, ignore_errors=True)
    for p in ('urls', 'urls.txt'):
        try:
            os.remove(os.path.join(out_pkgs, p))
        except OSError:
            pass

    size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(bundle) for f in fs)
    print('  %d conda packages, %d wheels, %.0f MB in %s' % (len(rows) - len(wheels), len(wheels), size / 1e6, bundle))
    if missing:
        print('  ERROR: no archive found for: ' + ', '.join(missing))
        print('  The bundle is INCOMPLETE and has not been finished. Run the bundle maker again.')
        return 1
    n = write_manifest(bundle)                     # V3.2 (audit F21): hash-locked
    print('  bundle_manifest.json: SHA-256 of %d files' % n)
    return verify(bundle)


MINIFORGE_SHA256 = {'Windows-x86_64.exe': '92df4871de8838c5651aa799aff9cdf2c770e1d0695e4654a5419640802b6b4c', 'Linux-x86_64.sh': '28bc73d1cc37d6db2c5eb3757bc4c79b31803b7bed505bc67ec8141e7e4e2c4e', 'Linux-aarch64.sh': '7abb8d7bffa75e12ead6760d090973a7a49ea26b36717717239464b5657c1455', 'MacOSX-arm64.sh': 'e661edc406c2e4894e965e4279fdc295650dceb6e1f3a851e38c8768e6312522', 'MacOSX-x86_64.sh': '9c6a6b0ce89348adcb70ef221a6b289442c20173fff27a2c54a8397de02ce496'}      # VLF SID Neural Studio V1.6 BETA (audit F21): release 25.11.0-0


def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def write_manifest(bundle):
    """bundle_manifest.json: SHA-256 and size of every file of the bundle (hash-locked)."""
    files = []
    for dp, _ds, fs in os.walk(bundle):
        for f in sorted(fs):
            full = os.path.join(dp, f)
            rel = os.path.relpath(full, bundle).replace(os.sep, '/')
            if rel == 'bundle_manifest.json':
                continue
            files.append({'file': rel, 'bytes': os.path.getsize(full), 'sha256': _sha256(full)})
    man = {'schema': 1, 'created_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
           'platform': sys.platform, 'files': files}
    with open(os.path.join(bundle, 'bundle_manifest.json'), 'w', encoding='utf-8') as fh:
        json.dump(man, fh, indent=1)
    return len(files)


def verify(bundle):
    """Checks the bundle against bundle_manifest.json and packages_explicit.txt. 0 = complete and unchanged."""
    p = os.path.join(bundle, 'bundle_manifest.json')
    if not os.path.exists(p):
        print('  The offline bundle has no bundle_manifest.json (made before V3.2) - it cannot be checked.')
        print('  Make it again with the Make_Offline_Bundle script.')
        return 1
    man = json.load(open(p, encoding='utf-8'))
    bad = []
    for f in man.get('files', []):
        full = os.path.join(bundle, f['file'])
        if not os.path.exists(full):
            bad.append('missing  ' + f['file'])
        elif os.path.getsize(full) != f['bytes'] or _sha256(full) != f['sha256']:
            bad.append('changed  ' + f['file'])
    for k, v in MINIFORGE_SHA256.items():
        mf = os.path.join(bundle, 'Miniforge3-' + k)
        if os.path.exists(mf) and _sha256(mf) != v:
            bad.append('Miniforge3-%s is not the published 25.11.0-0 file' % k)
    ex = os.path.join(bundle, 'packages_explicit.txt')
    if os.path.exists(ex):
        have = set(os.listdir(os.path.join(bundle, 'pkgs'))) if os.path.isdir(os.path.join(bundle, 'pkgs')) else set()
        for ln in open(ex, encoding='utf-8'):
            ln = ln.strip()
            if ln.startswith('http'):
                fn = ln.split('#')[0].rsplit('/', 1)[-1]
                if fn not in have:
                    bad.append('no archive for ' + fn)
    else:
        bad.append('missing  packages_explicit.txt')
    if bad:
        print('  Offline bundle check FAILED:')
        for b in bad[:40]:
            print('    ' + b)
        if len(bad) > 40:
            print('    ... and %d more' % (len(bad) - 40))
        return 1
    print('  Offline bundle check: %d files, all present and unchanged.' % len(man.get('files', [])))
    return 0


def make_zip(folder, platform_label):
    """VLF SID Neural Studio V2.6 (281126): the self-contained bundle - one ZIP holding the whole Standalone
    folder with VLF_SID_offline inside, next to the folder (or inside it if the folder above cannot be written).
    Copy it to the computer without internet, unzip it and run the installer there."""
    import zipfile
    folder = os.path.abspath(folder)
    name = os.path.basename(folder.rstrip('\\/'))
    stamp = datetime.datetime.now().strftime('%d%m%y')
    base = name.replace('_Standalone', '') + '_Standalone_Offline_%s_%s.zip' % (platform_label, stamp)
    targets = [os.path.join(os.path.dirname(folder), base), os.path.join(folder, base)]
    skip_names = {'ra_runtime.txt', '__pycache__'}
    for target in targets:
        try:
            tmp = target + '.part'
            n = 0
            with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED, allowZip64=True) as z:
                for root, dirs, files in os.walk(folder):
                    dirs[:] = [d for d in dirs if d not in skip_names]
                    for f in files:
                        full = os.path.join(root, f)
                        if f in skip_names or f.endswith(('.zip', '.zip.part', '.pyc')) and \
                                os.path.dirname(full) == folder:
                            continue
                        if f.endswith('.pyc'):
                            continue
                        rel = os.path.relpath(full, folder)
                        # packages are already compressed: store them, which is much faster
                        ct = zipfile.ZIP_STORED if f.endswith(('.conda', '.bz2', '.whl', '.exe', '.sh')) and \
                            'VLF_SID_offline' in rel else zipfile.ZIP_DEFLATED
                        z.write(full, os.path.join(name, rel), compress_type=ct)
                        n += 1
                        if n % 200 == 0:
                            print('    %d files ...' % n, flush=True)
            if os.path.exists(target):
                os.remove(target)
            os.replace(tmp, target)
            print('  Self-contained bundle: %s (%d files, %.0f MB)' % (target, n, os.path.getsize(target) / 1e6))
            return 0
        except Exception as ex:
            print('  Could not write %s: %s' % (target, ex))
            try:
                os.remove(target + '.part')
            except Exception:
                pass
    print('  WARNING: the self-contained ZIP could not be made - zip the Standalone folder by hand instead.')
    return 1


if __name__ == '__main__':
    if len(sys.argv) >= 3 and sys.argv[1] == 'verify':
        sys.exit(verify(sys.argv[2]))
    if len(sys.argv) >= 4 and sys.argv[1] == 'zip':
        sys.exit(make_zip(sys.argv[2], sys.argv[3]))
    sys.exit(main())
