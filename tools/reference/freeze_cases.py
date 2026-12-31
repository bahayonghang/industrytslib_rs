"""从已核实的 4.0.1 环境采集首批以外的 CPU 参考。写出待批规则，不执行 Rust。"""

import argparse
import tempfile
from contextlib import chdir
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path

from case_sources import check_examples, register_objects, synthetic_reference
from casebook import GENERATORS, IDS, VERSION, candidate, describe, link
from evidence import digest, inventory, resolve_output, save
from freeze import environment
from samples import CHANNEL, SOURCES, synthetic, yangquan


def capture(number, module, env, line, values, private):
    packs = {}
    for scene, series in (('synthetic', None), ('yangquan', values)):
        if scene == 'synthetic' and number in (19, 34, 35):
            items = synthetic_reference(number, module, private)
        else:
            items = module.generate(synthetic() if scene == 'synthetic' else series)
        if scene == 'yangquan':
            for name, branches in getattr(module, 'SYNTHETIC_ONLY', {}).items():
                for branch in branches:
                    del items[name][branch]
        if not IDS[number]:
            if items.keys() != {'monitoring'}:
                raise ValueError('监测契约不登记新算法')
            items = {scene: items['monitoring']}
        source = 'synthetic-v1' if scene == 'synthetic' else dict(
            files=SOURCES, first_line=line, length=len(series), channel=CHANNEL, unit='degC', quality_used=False)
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
    check_examples()
    line, real = yangquan(dataset)
    if line != 2:
        raise ValueError('阳泉窗口与首批参考不一致')
    # 每次使用两个新目录。生成中断时不覆盖以前的可复核原件，也不发布不完整的规则表。
    public.mkdir(parents=True, exist_ok=False)
    private.mkdir(parents=True, exist_ok=False)
    tickets, rules = {}, {}
    for number, generator in GENERATORS.items():
        with tempfile.TemporaryDirectory(dir=private) as scratch, chdir(scratch):
            module = import_module(generator)
            packs = capture(number, module, env, line, real, private)
            ticket = describe(number, packs, module, rules)
            register_objects(number, ticket, private, packs['synthetic']['items'])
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
