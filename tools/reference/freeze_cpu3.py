"""从已核实的 4.0.1 固定环境采集 #17 #20 #30 的 CPU 参考与待批规则表 4.0.1-cpu-3。"""

import argparse
import hashlib
import tempfile
from contextlib import chdir
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path

from casebook_cpu3 import GENERATORS, IDS, VERSION, candidate, describe, link
from evidence import digest, inventory, resolve_output, save
from freeze import environment
from samples import CHANNEL, SOURCES, synthetic, yangquan


def _export_pth_objects(number, module, items, private, ticket):
    if number not in (17, 20):
        return
    names = [n for n in IDS[number] if n != 'direct:training:dual_input']
    for name in names:
        case = items[name]['train_401']
        blob = module.legacy_checkpoint(case['inputs'])
        rel = f'{VERSION}-{number}-{name.split(":")[-1]}-train_401.pth'
        path = private / rel
        with path.open('xb') as stream:
            stream.write(blob)
        sha = hashlib.sha256(blob).hexdigest()
        ticket['references']['synthetic']['cases'][name]['train_401']['object'] = dict(
            reference=f'controlled:{rel}', sha256=sha, purpose='weights')
        if number == 20 and name.endswith('FutureCVGRUEncDec'):
            legacy_blob = module.legacy_checkpoint(case['inputs'], without_quality_head=True)
            lrel = f'{VERSION}-{number}-{name.split(":")[-1]}-legacy_no_qhead.pth'
            with (private / lrel).open('xb') as stream:
                stream.write(legacy_blob)
            ticket['references']['synthetic']['cases'][name]['contract']['object'] = dict(
                reference=f'controlled:{lrel}',
                sha256=hashlib.sha256(legacy_blob).hexdigest(),
                purpose='legacy_weights_without_quality_head',
            )


def capture(number, module, env, line, real):
    packs = {}
    for scene, series in (('synthetic', synthetic()), ('yangquan', real)):
        items = module.generate(series)
        source = 'synthetic-v1' if scene == 'synthetic' else dict(
            files=SOURCES, first_line=line, length=len(series),
            channel=CHANNEL, unit='degC', quality_used=False,
        )
        packs[scene] = dict(environment=env, source=source, items=items)
    return packs


def freeze(dataset, output, controlled):
    dataset = dataset.resolve()
    public, private = resolve_output(output, controlled)
    if any(p.is_relative_to(dataset) or dataset.is_relative_to(p) for p in (public, private)):
        raise ValueError('只读数据源不能与输出目录重叠')
    names = [name for ids in IDS.values() for name in ids]
    if len(names) != len(set(names)) or not set(names) <= inventory().keys():
        raise ValueError('归属票使用了重复或未登记的算法 ID')
    env = environment()
    line, real = yangquan(dataset)
    if line != 2:
        raise ValueError('阳泉窗口与首批参考不一致')
    public.mkdir(parents=True, exist_ok=False)
    private.mkdir(parents=True, exist_ok=False)
    tickets, rules = {}, {}
    for number, generator in GENERATORS.items():
        with tempfile.TemporaryDirectory(dir=private) as scratch, chdir(scratch):
            module = import_module(generator)
            packs = capture(number, module, env, line, real)
            ticket = describe(number, packs, module, rules)
            _export_pth_objects(number, module, packs['synthetic']['items'], private, ticket)
        tickets[number] = ticket
        for scene, pack in packs.items():
            dest = public if scene == 'synthetic' else private
            save(dest / link(number, scene).removeprefix('controlled:'), pack)
            count = sum(len(branches) for branches in pack['items'].values())
            print(f'#{number} {scene} {count} 条，{ticket["references"][scene]["reference_sha256"]}', flush=True)
    book = candidate(tickets, rules, datetime.now(UTC).isoformat())
    save(public / f'rules/{VERSION}.json', book)
    print(f'{VERSION} 待批 {len(rules)} 档，{digest({k: v for k, v in book.items() if k != "approval"})}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--controlled', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    freeze(args.dataset, args.output, args.controlled)
