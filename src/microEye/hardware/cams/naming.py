'''Exposure and laser tags in an experiment name.'''

import re

# '050_ms', '50ms', or with decimals below 10 ms: '0_5_ms', '1_25_ms'
EXPOSURE = re.compile(
    r'(?<!\d)(?:0_\d*[1-9]_ms|[1-9]_\d?[1-9]_ms|\d+_?ms)(?![A-Za-z])'
)
# '_488_40mA', '_638_1_5mW': a wavelength of 350 nm or more, then the value
LASER = re.compile(
    r'_(?:3[5-9]\d|[4-9]\d\d|1\d{3})_(?:\d{1,2}_)?\d+m[AW](?=_|$)'
)


def exposure_tag(ms: float) -> str:
    short = f'{ms:.3g}'
    if ms >= 10 or '.' not in short:
        return f'{ms:03.0f}_ms'
    return short.replace('.', '_') + '_ms'


def laser_tag(wavelength: int, value: float, unit: str) -> str:
    number = f'{value:g}' if value < 100 else f'{value:.0f}'
    return f'{wavelength}_{number}{unit}'.replace('.', '_')


def with_exposure(name: str, ms: float) -> str:
    '''`name` with its exposure tag replaced, or added at the end.'''
    tag = exposure_tag(ms)
    found = list(EXPOSURE.finditer(name))
    if not found:
        return f'{name}_{tag}'
    return name[: found[-1].start()] + tag + name[found[-1].end() :]


def with_lasers(name: str, tags: list[str]) -> str:
    '''`name` with its laser tags replaced by `tags`, at the end.'''
    return '_'.join([LASER.sub('', name), *tags])


def with_tags(name: str, ms: float, tags: list[str]) -> str:
    return with_lasers(with_exposure(LASER.sub('', name), ms), tags)
