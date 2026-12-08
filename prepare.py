"""Write a dataset as one flat file of raw bytes plus meta.json; no tokenizer anywhere.

    python prepare.py enwik8 path/to/enwik8      ->  data/enwik8/enwik8.bin, data/enwik8/meta.json

enwik8 is already raw bytes, so the .bin file is a copy; meta.json records its length and sha256, which every run checks.
"""
import hashlib, json, os, shutil, sys


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    return h.hexdigest()


def prepare(name, raw, root='data'):
    out = os.path.join(root, name)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, name + '.bin')
    shutil.copyfile(raw, path)
    meta = dict(name=name, bytes=os.path.getsize(path), sha256=sha256(path), source=os.path.basename(raw))
    with open(os.path.join(out, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=1)
    return meta


if __name__ == '__main__':
    print(prepare(sys.argv[1], sys.argv[2]))
